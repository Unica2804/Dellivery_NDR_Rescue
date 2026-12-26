"""POST /api/cron/reminders — one-reminder cron hook (M3)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Query

from src.agent.reminders import send_due_reminders

router = APIRouter(prefix="/api/cron", tags=["cron"])


@router.api_route("/reminders", methods=["GET", "POST"])
async def reminders(request: Request, sla_minutes: int | None = Query(default=None)):
    factory = request.app.state.session_factory
    if factory is None:
        raise HTTPException(500, "database is not configured")
    async with factory() as db:
        return await send_due_reminders(db, sla_minutes=sla_minutes)
