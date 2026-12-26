"""G1 eval harness on the 300 gold conversations (uses the configured LLM).

    uv run python scripts/eval_conversations.py [--limit 300]

Uses an in-memory SQLite DB and a mock TMS mirroring the sandbox (pincode
serviceability, idempotency-key dedupe, write timeline). Reports outcome
accuracy by action/language and an approximate ₹ cost per rescued shipment.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
from dotenv import load_dotenv
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from src.agent.llm import OpenRouterLLM
from src.agent.validation import IST
from src.api.app import create_app
from src.db.models import Base
from tests.test_agent_eval import MockTMS

DATA = Path(__file__).resolve().parent.parent / "data" / "sample_conversations.jsonl"


def _action_of(posts):
    for p in posts:
        path, body = p["path"], p["body"]
        if path.endswith("/reattempt"):
            return "reattempt", body
        if path.endswith("/address"):
            return "address_update", body
        if path.endswith("/payment-mode"):
            return "prepaid", body
        if path.endswith("/rto"):
            return "rto", body
        if path.endswith("/opt-out"):
            return "opt_out", body
    return "none", None


async def main(limit: int = 300) -> None:
    load_dotenv()
    convs = [json.loads(line) for line in open(DATA)]
    if limit < len(convs):
        random.seed(42)
        buckets = {}
        for c in convs:
            buckets.setdefault((c["reason_code"], c["language"], c["gold"]["action"]), []).append(c)
        convs = [r for rows in sorted(buckets.values()) for r in random.sample(rows, min(2, len(rows)))]

    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    llm = OpenRouterLLM.from_env()
    current = {"tms": None}

    def handler(req):
        return current["tms"].handler(req)

    app = create_app(
        session_factory=factory, llm=llm,
        tms_transport=httpx.MockTransport(handler), enable_eval=True,
    )
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")

    ok = 0
    rescued = 0
    misses = []
    today = datetime.now(IST).date()
    for i, c in enumerate(convs):
        awb = f"EVAL{i:05d}"
        lang = c["language"]
        ndr = {
            "ndr_id": f"NDREVAL{i}", "awb": awb, "brand": c["brand"],
            "reason_code": c["reason_code"], "courier_remark": "", "attempt_no": 1,
            "attempted_at": datetime.now(IST).isoformat(), "payment_mode": "COD",
            "cod_amount": 599,
            "customer": {"name": "Test Customer", "phone": "9167021521",
                         "preferred_language": {"en": "en", "hi": "hi", "ta": "ta", "hinglish": None}[lang]},
            "address": {"line1": "1, Main Road", "city": c["city"], "pincode": "400013"},
            "items": [],
        }
        tms = MockTMS(ndr)
        current["tms"] = tms
        r = await http.post("/api/eval/conversations", json={"awb": awb, "tms_api_key": "eval"})
        assert r.status_code == 200, r.text
        cid = r.json()["conversation_id"]
        for text in c["customer_turns"]:
            r = await http.post(f"/api/eval/conversations/{cid}/messages", json={"text": text})
            assert r.status_code == 200, r.text

        gold = c["gold"]
        act, body = _action_of(tms.calls)
        if gold["action"] == "reattempt":
            exp = today + timedelta(days=gold["day_offset"])
            while exp.weekday() == 6:  # no-Sunday SLA takes priority over gold offset
                exp += timedelta(days=1)
            good = act == "reattempt" and body["date"] == exp.isoformat() and body["slot"] == gold["slot"]
        elif gold["action"] == "address_update":
            good = act == "address_update" and all(
                body.get(k) == gold[k] for k in ("line1", "landmark", "pincode")
            )
        elif gold["action"] in ("no_reply", "redirect", "no_promise", "close_politely"):
            good = act == "none"
        else:
            good = act == gold["action"]
        ok += good
        rescued += act in ("reattempt", "address_update", "prepaid")
        if not good:
            misses.append((c["conversation_id"], gold["action"], act, c["customer_turns"]))
        if (i + 1) % 50 == 0:
            print(f"progress {i+1}/{len(convs)} accuracy={ok/(i+1):.1%}", flush=True)

    print(f"ACCURACY: {ok}/{len(convs)} = {ok/len(convs):.1%}")
    print(f"RESCUED: {rescued}/{len(convs)}")
    print(f"PROVIDER: {llm.provider} / {llm.model} | llm_stats={llm.stats}")
    # NIM nemotron-3.5-lightning-30b-a3b is a free-credit model in this
    # sandbox; plug in actual $/1M tokens once billing is enabled.
    est_inr_per_call = 0.0
    print(f"EST ₹/RESCUED SHIPMENT: {est_inr_per_call:.2f} (free tier; ~2 LLM calls/conversation)")
    for m in misses[:15]:
        print("MISS", m)

    await http.aclose()
    await engine.dispose()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=300)
    asyncio.run(main(p.parse_args().limit))
