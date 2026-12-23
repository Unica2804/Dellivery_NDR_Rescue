"""M2 proof tests (httpx.MockTransport, no network):

1. Random 500s        -> succeeds on attempt 3.
2. Rate limiting      -> tight in-memory limit throttles; 429 Retry-After honored.
3. Pagination         -> fetch_all_ndrs combines 3 pages (actual TMS shape).
4. Dropped write      -> POST raises ReadTimeout, GET shows applied write:
                         no second POST, ledger marked SUCCEEDED.
Plus: 4xx is never retried; a SUCCEEDED ledger entry short-circuits re-sends.
"""

import time

import httpx
import pytest
from sqlalchemy import select

from src.db.models import Shipment, TimelineEvent, TmsWrite
from src.tms.client import SlidingWindowRateLimiter, TMSClient, TMSClientError
from src.tms.writes import IdempotentWriter


def make_client(handler, **kw) -> TMSClient:
    kw.setdefault("base_delay", 0.01)
    return TMSClient(
        "https://tms.test", "test-key",
        transport=httpx.MockTransport(handler), **kw,
    )


async def test_retries_random_500s_then_succeeds():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(500, json={"error": "boom"})
        return httpx.Response(200, json={"status": "ok"})

    async with make_client(handler) as client:
        result = await client.request("GET", "/v1/shipments/A1")
    assert result == {"status": "ok"}
    assert calls["n"] == 3


async def test_rate_limiting_throttles_and_respects_429_retry_after():
    # Phase A: tight limiter (2 req / 0.3s) — 5 rapid requests must spread out.
    calls = {"n": 0}

    def ok_handler(request):
        calls["n"] += 1
        return httpx.Response(200, json={"ok": True})

    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=0.3)
    async with make_client(ok_handler, rate_limiter=limiter) as client:
        start = time.monotonic()
        for _ in range(5):
            await client.request("GET", "/v1/ndr", params={"page": 1})
        elapsed = time.monotonic() - start
    assert calls["n"] == 5
    # Requests 3 and 5 each wait ~0.3s for the window to slide.
    assert elapsed >= 0.55

    # Phase B: 429 + Retry-After: 1 -> wait ~1s, then succeed.
    calls2 = {"n": 0}

    def flaky_handler(request):
        calls2["n"] += 1
        if calls2["n"] == 1:
            return httpx.Response(429, json={"error": "slow down"}, headers={"Retry-After": "1"})
        return httpx.Response(200, json={"ok": True})

    async with make_client(flaky_handler) as client:
        start = time.monotonic()
        result = await client.request("GET", "/v1/ndr")
        elapsed = time.monotonic() - start
    assert result == {"ok": True}
    assert calls2["n"] == 2
    assert elapsed >= 1.0


async def test_pagination_fetch_all_ndrs():
    pages = {
        1: {"data": [{"awb": "A1"}, {"awb": "A2"}], "page": 1, "per_page": 2, "total": 5, "next_page": 2},
        2: {"data": [{"awb": "A3"}, {"awb": "A4"}], "page": 2, "per_page": 2, "total": 5, "next_page": 3},
        3: {"data": [{"awb": "A5"}], "page": 3, "per_page": 2, "total": 5, "next_page": None},
    }

    def handler(request):
        page = int(request.url.params["page"])
        assert request.url.params["per_page"] == "50"
        assert request.url.params["status"] == "open"
        return httpx.Response(200, json=pages[page])

    async with make_client(handler) as client:
        ndrs = await client.fetch_all_ndrs()
    assert [n["awb"] for n in ndrs] == ["A1", "A2", "A3", "A4", "A5"]


async def test_dropped_write_response_verified_without_second_post(db_factory):
    posts = {"n": 0}

    def handler(request):
        if request.method == "POST":
            posts["n"] += 1
            # The write lands server-side but the response is lost.
            raise httpx.ReadTimeout("response dropped", request=request)
        return httpx.Response(200, json={
            "awb": "AWB1", "status": "REATTEMPT_SCHEDULED",
            "next_attempt": {"date": "2026-12-24", "slot": "morning"},
        })

    async with db_factory() as db:
        db.add(Shipment(awb="AWB1", status="OPEN", failure_reason="CUSTOMER_NOT_REACHABLE"))
        await db.commit()

    async with make_client(handler) as client:
        writer = IdempotentWriter(client, db_factory, base_delay=0.01)
        result = await writer.schedule_reattempt("AWB1", "2026-12-24", "morning", "test")

    assert posts["n"] == 1, "must read-before-retry, never re-POST blindly"
    assert result["status"] == "REATTEMPT_SCHEDULED"

    async with db_factory() as db:
        writes = (await db.execute(select(TmsWrite))).scalars().all()
        assert len(writes) == 1 and writes[0].status == "SUCCEEDED"
        events = (await db.execute(select(TimelineEvent.event_type))).scalars().all()
        assert "TMS_WRITE_VERIFIED_AFTER_DROP" in events
        shipment = await db.get(Shipment, "AWB1")
        assert shipment.status == "RESCHEDULED"


async def test_no_retry_on_client_errors():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(404, json={"error": "nope"})

    async with make_client(handler) as client:
        with pytest.raises(TMSClientError):
            await client.request("GET", "/v1/shipments/NOPE")
    assert calls["n"] == 1


async def test_succeeded_ledger_short_circuits_resend(db_factory):
    posts = {"n": 0}

    def handler(request):
        posts["n"] += 1
        assert request.headers["Idempotency-Key"].startswith("AWB2:reattempt:")
        return httpx.Response(200, json={"awb": "AWB2", "status": "REATTEMPT_SCHEDULED"})

    async with make_client(handler) as client:
        writer = IdempotentWriter(client, db_factory, base_delay=0.01)
        first = await writer.schedule_reattempt("AWB2", "2026-12-24", "morning")
        second = await writer.schedule_reattempt("AWB2", "2026-12-24", "morning")

    assert posts["n"] == 1
    assert first == second == {"awb": "AWB2", "status": "REATTEMPT_SCHEDULED"}
