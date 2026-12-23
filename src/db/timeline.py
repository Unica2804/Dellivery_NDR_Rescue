"""Reusable timeline logger (M4 foundation).

Every subsystem calls log_timeline_event instead of inserting rows directly.
Metadata is PII-masked before it touches the DB or logs.
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from src.db.masking import mask_metadata
from src.db.models import TimelineEvent


async def log_timeline_event(
    db: AsyncSession,
    awb: str,
    event_type: str,
    actor: str,
    metadata: dict | None = None,
    *,
    commit: bool = True,
) -> TimelineEvent:
    event = TimelineEvent(
        awb=awb,
        event_type=event_type,
        actor=actor,
        event_metadata=mask_metadata(metadata or {}),
    )
    db.add(event)
    if commit:
        await db.commit()
    else:
        await db.flush()
    return event
