"""One-reminder scheduler (M3).

Sends exactly one reminder when an OPEN shipment has no customer reply
after the SLA window, then marks reminder_sent and logs REMINDER_SENT.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.agent.prompts import reminder_message
from src.agent.validation import normalize_lang
from src.db.models import Conversation, Message, Shipment
from src.db.timeline import log_timeline_event


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


async def send_due_reminders(
    db: AsyncSession,
    *,
    sla_minutes: int | None = None,
    now: datetime | None = None,
) -> dict:
    if sla_minutes is None:
        sla_minutes = int(os.environ.get("REMINDER_SLA_MINUTES", "120"))
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    cutoff = now - timedelta(minutes=sla_minutes)

    rows = (
        await db.execute(
            select(Conversation, Shipment)
            .join(Shipment, Shipment.awb == Conversation.awb)
            .where(
                Shipment.status == "OPEN",
                Shipment.reminder_sent.is_(False),
                Shipment.human_takeover.is_(False),
                Conversation.is_active.is_(True),
            )
        )
    ).all()

    sent = 0
    for conv, shipment in rows:
        last = (
            await db.execute(
                select(Message)
                .where(Message.conversation_id == conv.id)
                .order_by(Message.id.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if last is None or last.sender != "agent":
            continue
        if _utc(last.created_at) > cutoff:
            continue

        lang = normalize_lang(conv.language)
        text = reminder_message(shipment.brand_id, lang)
        db.add(Message(conversation_id=conv.id, sender="agent", text=text))
        shipment.reminder_sent = True
        await log_timeline_event(
            db,
            shipment.awb,
            "REMINDER_SENT",
            "agent",
            {"language": lang},
            commit=False,
        )
        sent += 1

    await db.commit()
    return {"reminders_sent": sent, "sla_minutes": sla_minutes}
