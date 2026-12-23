"""Postgres-backed sliding-window rate limiter.

All serverless instances share the `tms_rate_limit_hits` table, so the
aggregate outgoing TMS traffic stays under the 30 req/min/key cap even
when several functions run concurrently. (A single-process deployment can
use the in-memory limiter in src.tms.client instead.)

Note: count-then-insert is not perfectly atomic across concurrent
instances; with the default 28/min cap (buffer under the TMS 30/min) and
429+Retry-After handling in the client, brief overshoot is absorbed.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.db.models import TmsRateLimitHit


class DatabaseRateLimiter:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        max_requests: int = 28,
        window_seconds: float = 60.0,
    ) -> None:
        self._factory = session_factory
        self.max_requests = max_requests
        self.window_seconds = window_seconds

    async def acquire(self) -> None:
        while True:
            wait = await self._try_acquire()
            if wait <= 0:
                return
            await asyncio.sleep(wait)

    async def _try_acquire(self) -> float:
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(seconds=self.window_seconds)
        async with self._factory() as db:
            await db.execute(delete(TmsRateLimitHit).where(TmsRateLimitHit.created_at < cutoff))
            count = await db.scalar(
                select(func.count()).select_from(TmsRateLimitHit)
            )
            if count is not None and count >= self.max_requests:
                oldest = await db.scalar(
                    select(TmsRateLimitHit.created_at)
                    .order_by(TmsRateLimitHit.created_at.asc())
                    .limit(1)
                )
                await db.commit()
                if oldest is None:
                    return 0.0
                if oldest.tzinfo is None:
                    oldest = oldest.replace(tzinfo=timezone.utc)
                return max(0.0, (oldest + timedelta(seconds=self.window_seconds) - now).total_seconds())
            db.add(TmsRateLimitHit(created_at=now))
            await db.commit()
            return 0.0
