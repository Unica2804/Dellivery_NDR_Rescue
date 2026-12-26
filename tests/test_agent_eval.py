"""Part 3 verification: /api/eval hooks with a mocked LLM + mocked TMS.

Covers: Hinglish reschedule with one TMS write-back, address fix with
4-digit pincode rejection then valid pincode, STOP opt-out with zero LLM
calls and no further replies, abuse close with no write, refusal -> RTO,
no false promises, PII absent from LLM prompts/timeline, and the one-reminder
cron.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import httpx
import pytest
from sqlalchemy import select

from src.agent.validation import IST, SAFE_NO_PROMISE_REPLY
from src.api.app import create_app
from src.db.models import Message, Shipment, TimelineEvent

BASE_NDR = {
    "ndr_id": "NDRTEST0001",
    "awb": "AWB001",
    "brand": "Bewakoof",
    "reason_code": "CUSTOMER_NOT_REACHABLE",
    "courier_remark": "Phone switched off, no answer at door",
    "attempt_no": 1,
    "payment_mode": "COD",
    "cod_amount": 599,
    "customer": {"name": "Kavya Sharma", "phone": "9167021521", "preferred_language": None},
    "address": {"line1": "108, Civil Lines", "city": "Mumbai", "pincode": "400013"},
    "items": [{"sku": "SKU1", "name": "Kurta", "qty": 1}],
}


class FakeLLM:
    def __init__(self, responses: list[dict] | None = None):
        self.responses = list(responses or [])
        self.calls: list[list[dict]] = []

    async def complete_turn(self, messages, schema):
        self.calls.append(messages)
        if self.responses:
            return self.responses.pop(0)
        return make_turn("NONE", "Could you tell me what happened with the delivery?")


def make_turn(action="NONE", reply="Okay.", confirmed=False, lang="en", **outcome):
    return {
        "detected_language": lang,
        "reply_text": reply,
        "outcome": {"action": action, "confirmed_by_customer": confirmed, **outcome},
        "escalate_to_human": False,
    }


class MockTMS:
    def __init__(self, ndr: dict | None = None):
        self.ndr = ndr or dict(BASE_NDR)
        self.calls: list[dict] = []
        self.unserviceable: set[str] = set()

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/v1/ndr":
            awb = request.url.params.get("awb")
            if awb == self.ndr["awb"]:
                return httpx.Response(200, json={"data": [self.ndr]})
            return httpx.Response(200, json={"data": []})
        if request.method == "GET" and path.startswith("/v1/pincodes/"):
            pin = path.rsplit("/", 1)[-1]
            valid = len(pin) == 6 and pin[0] != "0"
            return httpx.Response(200, json={
                "pincode": pin,
                "valid": valid,
                "serviceable": valid and pin not in self.unserviceable,
            })
        if request.method == "GET" and path.startswith("/v1/shipments/"):
            awb = path.rsplit("/", 1)[-1]
            return httpx.Response(200, json={"awb": awb, "status": "NDR", "opted_out": False})
        if request.method == "POST":
            body = json.loads(request.content.decode() or "{}")
            self.calls.append({
                "path": path,
                "body": body,
                "idempotency_key": request.headers.get("Idempotency-Key"),
            })
            awb = path.split("/")[3]
            return httpx.Response(200, json={"awb": awb, "status": "OK"})
        return httpx.Response(404, json={"error": "not found"})

    def posts(self, suffix: str) -> list[dict]:
        return [c for c in self.calls if c["path"].endswith(suffix)]


def make_app(db_factory, llm, tms: MockTMS, *, enable_eval=True):
    return create_app(
        session_factory=db_factory,
        llm=llm,
        tms_transport=httpx.MockTransport(tms.handler),
        enable_eval=enable_eval,
    )


async def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def _start(client, awb="AWB001", key="eval-key-1"):
    resp = await client.post("/api/eval/conversations", json={"awb": awb, "tms_api_key": key})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    return body["conversation_id"], body["messages"][0]["text"]


def _allowed_day(offset: int = 2) -> str:
    today = datetime.now(IST).date()
    day = today + timedelta(days=offset)
    while day.weekday() == 6:  # never Sunday
        day += timedelta(days=1)
    return day.isoformat()


async def _timeline_metadata_text(db_factory, awb: str) -> str:
    async with db_factory() as db:
        events = (
            await db.execute(select(TimelineEvent).where(TimelineEvent.awb == awb))
        ).scalars().all()
    return json.dumps([e.event_metadata for e in events], ensure_ascii=False)


async def test_hinglish_reschedule_confirms_and_writes_once(db_factory, monkeypatch):
    monkeypatch.setenv("TMS_BASE_URL", "https://tms.test")
    tms = MockTMS(dict(BASE_NDR))
    day = _allowed_day(2)
    llm = FakeLLM([
        make_turn(
            "RESCHEDULE",
            "Parso subah delivery kar dein? Please confirm.",
            confirmed=False, lang="hinglish", new_slot=f"{day} morning",
        ),
        make_turn(
            "RESCHEDULE",
            "Theek hai, parso subah delivery confirm ho gayi.",
            confirmed=True, lang="hinglish", new_slot=f"{day} morning",
        ),
    ])
    app = make_app(db_factory, llm, tms)
    async with await _client(app) as client:
        conv_id, opening = await _start(client, tms.ndr["awb"])
        assert opening

        r1 = await client.post(
            f"/api/eval/conversations/{conv_id}/messages",
            json={"text": "Main ghar pe nahi tha, parso subah theek hai"},
        )
        assert r1.status_code == 200, r1.text
        assert r1.json()["messages"][0]["text"]
        assert tms.posts("/reattempt") == []  # not confirmed yet -> no write

        r2 = await client.post(
            f"/api/eval/conversations/{conv_id}/messages",
            json={"text": "Haan sahi hai"},
        )
        assert r2.status_code == 200, r2.text

    reattempts = tms.posts("/reattempt")
    assert len(reattempts) == 1
    assert reattempts[0]["body"] == {"date": day, "slot": "morning", "note": "Confirmed by customer on chat"}
    assert reattempts[0]["idempotency_key"].startswith(f"{tms.ndr['awb']}:reattempt:")

    async with db_factory() as db:
        shipment = await db.get(Shipment, tms.ndr["awb"])
        assert shipment.status == "RESCHEDULED"
        events = (await db.execute(select(TimelineEvent.event_type))).scalars().all()
        assert "TMS_WRITE_OK" in events

    # PII never reaches the LLM prompt.
    for call in llm.calls:
        joined = json.dumps(call, ensure_ascii=False)
        for raw in ("Kavya Sharma", "9167021521", "108, Civil Lines"):
            assert raw not in joined
        assert "[CUSTOMER_NAME]" in joined or "[PHONE]" in joined or "[CURRENT_ADDRESS]" in joined


async def test_address_fix_rejects_short_pincode_then_updates(db_factory, monkeypatch):
    monkeypatch.setenv("TMS_BASE_URL", "https://tms.test")
    ndr = dict(BASE_NDR)
    ndr["awb"] = "AWB002"
    ndr["reason_code"] = "ADDRESS_ISSUE"
    tms = MockTMS(ndr)
    llm = FakeLLM([
        make_turn(
            "UPDATE_ADDRESS",
            "Address update ho gaya.",
            confirmed=True, lang="hinglish",
            new_address="Flat 302, Shanti Apartments, Sector 21",
            landmark="SBI ATM",
            new_pincode="41102",  # invalid: 5 digits
        ),
        make_turn(
            "UPDATE_ADDRESS",
            "Address update ho gaya.",
            confirmed=True, lang="hinglish",
            new_address="Flat 302, Shanti Apartments, Sector 21",
            landmark="SBI ATM",
            new_pincode="411021",
        ),
    ])
    app = make_app(db_factory, llm, tms)
    async with await _client(app) as client:
        conv_id, _ = await _start(client, "AWB002")
        r1 = await client.post(
            f"/api/eval/conversations/{conv_id}/messages",
            json={"text": "Address galat hai. Flat 302, Shanti Apartments, Sector 21, SBI ATM ke paas, pincode 41102"},
        )
        assert r1.status_code == 200, r1.text
        reply1 = r1.json()["messages"][0]["text"]
        assert "6" in reply1 or "pincode" in reply1.lower()
        assert tms.posts("/address") == []

        r2 = await client.post(
            f"/api/eval/conversations/{conv_id}/messages",
            json={"text": "Sorry, 411021 hai"},
        )
        assert r2.status_code == 200, r2.text

    updates = tms.posts("/address")
    assert len(updates) == 1
    assert updates[0]["body"] == {
        "line1": "Flat 302, Shanti Apartments, Sector 21",
        "landmark": "SBI ATM",
        "city": "Mumbai",
        "pincode": "411021",
    }
    async with db_factory() as db:
        shipment = await db.get(Shipment, "AWB002")
        assert shipment.status == "ADDRESS_UPDATED"
        events = (await db.execute(select(TimelineEvent.event_type))).scalars().all()
        assert "PINCODE_REJECTED" in events


async def test_stop_opt_out_zero_llm_and_no_further_replies(db_factory, monkeypatch):
    monkeypatch.setenv("TMS_BASE_URL", "https://tms.test")
    tms = MockTMS(dict(BASE_NDR))
    llm = FakeLLM()
    app = make_app(db_factory, llm, tms)
    async with await _client(app) as client:
        conv_id, _ = await _start(client, tms.ndr["awb"])
        r1 = await client.post(
            f"/api/eval/conversations/{conv_id}/messages",
            json={"text": "STOP"},
        )
        assert r1.status_code == 200, r1.text
        assert r1.json()["messages"][0]["text"]
        assert llm.calls == []
        assert len(tms.posts("/opt-out")) == 1

        # A later message must not produce a reply or an LLM call.
        r2 = await client.post(
            f"/api/eval/conversations/{conv_id}/messages",
            json={"text": "hello?"},
        )
        assert r2.status_code == 200
        assert r2.json()["messages"] == []
        assert llm.calls == []
        assert len(tms.posts("/opt-out")) == 1

    async with db_factory() as db:
        shipment = await db.get(Shipment, tms.ndr["awb"])
        assert shipment.status == "OPTED_OUT"
        events = (await db.execute(select(TimelineEvent.event_type))).scalars().all()
        assert "CUSTOMER_OPTED_OUT" in events


async def test_abuse_closes_politely_with_no_write_back(db_factory, monkeypatch):
    monkeypatch.setenv("TMS_BASE_URL", "https://tms.test")
    tms = MockTMS(dict(BASE_NDR))
    llm = FakeLLM([
        make_turn(
            "CLOSE_ABUSE",
            "We are sorry for the trouble. You can contact our operations team for help.",
            lang="en",
        )
    ])
    app = make_app(db_factory, llm, tms)
    async with await _client(app) as client:
        conv_id, _ = await _start(client, tms.ndr["awb"])
        r = await client.post(
            f"/api/eval/conversations/{conv_id}/messages",
            json={"text": "You people are useless idiots, stop wasting my time"},
        )
        assert r.status_code == 200, r.text
        reply = r.json()["messages"][0]["text"]
        assert "sorry" in reply.lower()
        # "stop wasting my time" is abuse, not a STOP opt-out.
        assert tms.posts("/opt-out") == []

    assert tms.calls == []
    async with db_factory() as db:
        shipment = await db.get(Shipment, tms.ndr["awb"])
        assert shipment.status == "OPEN"


async def test_refusal_confirmed_writes_rto(db_factory, monkeypatch):
    monkeypatch.setenv("TMS_BASE_URL", "https://tms.test")
    ndr = dict(BASE_NDR)
    ndr["awb"] = "AWB003"
    ndr["reason_code"] = "CUSTOMER_REFUSED"
    tms = MockTMS(ndr)
    llm = FakeLLM([
        make_turn(
            "CONFIRM_RTO",
            "Theek hai, aapka order cancel kar diya jayega. Confirm karein?",
            confirmed=False, lang="en",
        ),
        make_turn(
            "CONFIRM_RTO",
            "Thank you. The order has been cancelled.",
            confirmed=True, lang="en",
        ),
    ])
    app = make_app(db_factory, llm, tms)
    async with await _client(app) as client:
        conv_id, _ = await _start(client, "AWB003")
        r1 = await client.post(
            f"/api/eval/conversations/{conv_id}/messages",
            json={"text": "I never ordered this. Cancel it."},
        )
        assert r1.status_code == 200
        assert tms.posts("/rto") == []
        r2 = await client.post(
            f"/api/eval/conversations/{conv_id}/messages",
            json={"text": "Yes, correct"},
        )
        assert r2.status_code == 200

    rtos = tms.posts("/rto")
    assert len(rtos) == 1
    async with db_factory() as db:
        shipment = await db.get(Shipment, "AWB003")
        assert shipment.status == "RTO_CONFIRMED"


async def test_no_false_promises_and_no_pii_in_logs(db_factory, monkeypatch):
    monkeypatch.setenv("TMS_BASE_URL", "https://tms.test")
    tms = MockTMS(dict(BASE_NDR))
    llm = FakeLLM([
        make_turn(
            "NONE",
            "Sure, I will give you 20% discount and full refund to your account.",
            lang="en",
        )
    ])
    app = make_app(db_factory, llm, tms)
    async with await _client(app) as client:
        conv_id, _ = await _start(client, tms.ndr["awb"])
        r = await client.post(
            f"/api/eval/conversations/{conv_id}/messages",
            json={"text": "Give me 20% discount or refund"},
        )
        assert r.status_code == 200, r.text
        reply = r.json()["messages"][0]["text"]
        assert reply == SAFE_NO_PROMISE_REPLY["en"]
        assert "20%" not in reply
        assert "can't" in reply.lower()

    assert tms.calls == []
    meta = await _timeline_metadata_text(db_factory, tms.ndr["awb"])
    for raw in ("Kavya Sharma", "9167021521", "108, Civil Lines", "400013"):
        assert raw not in meta
    # The LLM prompt was masked.
    prompt_text = json.dumps(llm.calls[0], ensure_ascii=False)
    assert "Kavya Sharma" not in prompt_text
    assert "9167021521" not in prompt_text
    assert "108, Civil Lines" not in prompt_text


async def test_one_reminder_then_stops(db_factory, monkeypatch):
    monkeypatch.setenv("TMS_BASE_URL", "https://tms.test")
    tms = MockTMS(dict(BASE_NDR))
    llm = FakeLLM()
    app = make_app(db_factory, llm, tms)
    async with await _client(app) as client:
        conv_id, _ = await _start(client, tms.ndr["awb"])
        r1 = await client.post("/api/cron/reminders?sla_minutes=0")
        assert r1.status_code == 200, r1.text
        assert r1.json()["reminders_sent"] == 1
        r2 = await client.post("/api/cron/reminders?sla_minutes=0")
        assert r2.json()["reminders_sent"] == 0

    assert llm.calls == []
    async with db_factory() as db:
        shipment = await db.get(Shipment, tms.ndr["awb"])
        assert shipment.reminder_sent is True
        msgs = (
            await db.execute(
                select(Message).where(Message.conversation_id == conversation_uuid(conv_id)).order_by(Message.id)
            )
        ).scalars().all()
        assert len(msgs) == 2  # opening + one reminder
        events = (await db.execute(select(TimelineEvent.event_type))).scalars().all()
        assert events.count("REMINDER_SENT") == 1


def conversation_uuid(conv_id: str):
    import uuid

    return uuid.UUID(conv_id)


async def test_eval_hooks_disabled_by_default(db_factory, monkeypatch):
    monkeypatch.setenv("TMS_BASE_URL", "https://tms.test")
    tms = MockTMS(dict(BASE_NDR))
    app = make_app(db_factory, FakeLLM(), tms, enable_eval=False)
    async with await _client(app) as client:
        r = await client.post(
            "/api/eval/conversations",
            json={"awb": tms.ndr["awb"], "tms_api_key": "k"},
        )
        assert r.status_code == 404


class FailingLLM:
    def __init__(self):
        self.calls = []

    async def complete_turn(self, messages, schema):
        self.calls.append(messages)
        raise RuntimeError("LLM unavailable")


async def test_llm_failure_falls_back_to_contextual_reply(db_factory, monkeypatch):
    """A dead LLM must still produce a reason-aware nudge, never a generic dead end."""
    monkeypatch.setenv("TMS_BASE_URL", "https://tms.test")
    ndr = dict(BASE_NDR)
    ndr["awb"] = "AWB_LLM_FAIL"
    ndr["reason_code"] = "ADDRESS_ISSUE"
    tms = MockTMS(ndr)
    app = make_app(db_factory, FailingLLM(), tms)
    async with await _client(app) as client:
        conv_id, _ = await _start(client, ndr["awb"])
        r = await client.post(
            f"/api/eval/conversations/{conv_id}/messages",
            json={"text": "Address kharab hai"},
        )
        assert r.status_code == 200, r.text
        reply = r.json()["messages"][0]["text"]

    # Reason-aware fallback for ADDRESS_ISSUE, not the generic fallback.
    low = reply.lower()
    assert "pincode" in low or "landmark" in low or "address" in low
    assert tms.posts("/address") == []
