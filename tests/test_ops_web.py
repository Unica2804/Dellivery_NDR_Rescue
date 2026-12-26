"""M5 web console smoke tests (SQLite factory, no Neon/network)."""

import httpx
import pytest
from sqlalchemy import select

from src.api.app import create_app
from src.db.models import Conversation, Message, Shipment, TimelineEvent
from src.web.routes import invalidate_ops_cache


@pytest.fixture
def seeded_db(db_factory):
    import asyncio

    async def seed():
        async with db_factory() as db:
            db.add_all([
                Shipment(awb="AWB1", brand_id="Plum", failure_reason="ADDRESS_ISSUE",
                         status="RESCHEDULED", city="Mumbai"),
                Shipment(awb="AWB2", brand_id="boAt", failure_reason="CUSTOMER_REFUSED",
                         status="OPEN", city="Pune"),
                Shipment(awb="AWB3", brand_id="Plum", failure_reason="COD_NOT_READY",
                         status="OPEN", city="Delhi"),
            ])
            await db.flush()
            db.add(Conversation(awb="AWB1", channel="web", language="hinglish"))
            await db.flush()
            db.add_all([
                TimelineEvent(awb="AWB1", event_type="CONVERSATION_STARTED", actor="agent", event_metadata={}),
                TimelineEvent(awb="AWB1", event_type="MSG_SENT", actor="agent", event_metadata={}),
                TimelineEvent(awb="AWB1", event_type="TMS_WRITE_OK", actor="system", event_metadata={}),
            ])
            await db.commit()
    asyncio.get_event_loop().run_until_complete(seed())
    invalidate_ops_cache()
    return db_factory


async def _app(seeded_db):
    return create_app(session_factory=seeded_db, llm=None, enable_eval=False)


async def test_ops_page_metrics_and_filters(seeded_db):
    app = await _app(seeded_db)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        page = await c.get("/ops")
        assert page.status_code == 200
        assert "AWB1" in page.text and "auto-refresh 20s" in page.text

        m = await c.get("/ops/partials/metrics")
        assert m.status_code == 200
        assert "1" in m.text  # contacted=1, resolved=1

        q = await c.get("/ops/partials/queue", params={"brand": "Plum", "status": "OPEN"})
        assert "AWB3" in q.text and "AWB1" not in q.text and "AWB2" not in q.text

        q2 = await c.get("/ops/partials/queue", params={"q": "AWB2"})
        assert "AWB2" in q2.text and "AWB1" not in q2.text


async def test_takeover_makes_ai_silent_and_ops_reply_reaches_customer(seeded_db):
    app = await _app(seeded_db)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as c:
        async with seeded_db() as db:
            conv_id = str((await db.execute(select(Conversation).where(Conversation.awb == "AWB1"))).scalar_one().id)

        r = await c.post("/ops/shipments/AWB1/takeover")
        assert r.status_code == 200
        assert "Release to AI" in r.text and "HUMAN_TAKEOVER_ENABLED" in r.text

        r2 = await c.post("/ops/shipments/AWB1/reply", data={"text": "Hello from ops"})
        assert "Hello from ops" in r2.text
        chat = await c.get(f"/chat/{conv_id}/messages")
        assert "Hello from ops" in chat.text

        async with seeded_db() as db:
            s = await db.get(Shipment, "AWB1")
            assert s.human_takeover is True
            types = (await db.execute(select(TimelineEvent.event_type).where(TimelineEvent.awb == "AWB1"))).scalars().all()
            assert "HUMAN_MSG_SENT" in types
