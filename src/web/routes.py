"""Web + HTMX routes (M5): WhatsApp-style customer chat and ops console.

All pages are Python-served (Jinja2 + Tailwind CDN + HTMX CDN) with no JS
build step. Live updates use short polling (hx-trigger="every Ns").
"""

from __future__ import annotations

import os
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import case, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from src.agent.orchestrator import run_turn
from src.agent.prompts import opening_message
from src.agent.validation import IST
from src.api.eval import get_ndr_cached
from src.db.models import Conversation, Message, Shipment, TimelineEvent
from src.db.timeline import log_timeline_event
from src.tms.client import TMSClient, TMSClientError
from src.tms.writes import IdempotentWriter

router = APIRouter(tags=["web"])

templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))

RESOLVED_STATUSES = (
    "RESCHEDULED",
    "ADDRESS_UPDATED",
    "PREPAID_SWITCHED",
    "RTO_CONFIRMED",
)
RESCUED_STATUSES = ("RESCHEDULED", "ADDRESS_UPDATED", "PREPAID_SWITCHED")
ALL_STATUSES = (
    "OPEN",
    "RESCHEDULED",
    "ADDRESS_UPDATED",
    "PREPAID_SWITCHED",
    "RTO_CONFIRMED",
    "OPTED_OUT",
)

_STATUS_CLASSES = {
    "OPEN": "bg-blue-100 text-blue-700",
    "RESCHEDULED": "bg-emerald-100 text-emerald-700",
    "ADDRESS_UPDATED": "bg-teal-100 text-teal-700",
    "PREPAID_SWITCHED": "bg-purple-100 text-purple-700",
    "RTO_CONFIRMED": "bg-slate-200 text-slate-700",
    "OPTED_OUT": "bg-rose-100 text-rose-700",
}


def _status_class(status: str | None) -> str:
    return _STATUS_CLASSES.get((status or "OPEN").upper(), "bg-slate-200 text-slate-700")


def _fmt_ist(value: datetime | None) -> str:
    if value is None:
        return "—"
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(IST).strftime("%d %b %H:%M")


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.1f}h"


def _seconds_between(start: datetime | None, end: datetime | None) -> float | None:
    if start is None or end is None:
        return None
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)
    return (end - start).total_seconds()


templates.env.globals["status_class"] = _status_class
templates.env.filters["ist"] = _fmt_ist


# ---- helpers ---------------------------------------------------------------


def _factory(request: Request):
    factory = request.app.state.session_factory
    if factory is None:
        raise HTTPException(500, "database is not configured")
    return factory


def _tms_client(request: Request, api_key: str) -> TMSClient:
    base_url = os.environ.get("TMS_BASE_URL", "https://d2fx6o52qv8n2b.cloudfront.net")
    transport = getattr(request.app.state, "tms_transport", None)
    limiter = getattr(request.app.state, "shared_tms_limiter", None)
    return TMSClient(base_url, api_key, transport=transport, rate_limiter=limiter)


def _parse_uuid(conversation_id: str) -> uuid.UUID:
    try:
        return uuid.UUID(conversation_id)
    except ValueError as exc:
        raise HTTPException(404, "conversation not found") from exc


async def _messages(db: AsyncSession, conversation_id) -> list[Message]:
    return (
        await db.execute(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.id.asc())
        )
    ).scalars().all()


async def _latest_conversation(db: AsyncSession, awb: str) -> Conversation | None:
    return (
        await db.execute(
            select(Conversation)
            .where(Conversation.awb == awb)
            .order_by(Conversation.created_at.desc(), Conversation.id.desc())
            .limit(1)
        )
    ).scalar_one_or_none()


async def _timeline(db: AsyncSession, awb: str) -> list[TimelineEvent]:
    return (
        await db.execute(
            select(TimelineEvent)
            .where(TimelineEvent.awb == awb)
            .order_by(TimelineEvent.created_at.asc(), TimelineEvent.id.asc())
        )
    ).scalars().all()


async def _detail_context(request: Request, db: AsyncSession, awb: str) -> dict:
    shipment = await db.get(Shipment, awb)
    if shipment is None:
        raise HTTPException(404, "shipment not found")
    conv = await _latest_conversation(db, awb)
    messages = await _messages(db, conv.id) if conv is not None else []
    timeline = await _timeline(db, awb)
    return {
        "request": request,
        "shipment": shipment,
        "conversation": conv,
        "messages": messages,
        "timeline": timeline,
    }


# ---- lightweight per-process TTL cache ------------------------------------


_CACHE: dict[str, tuple[float, object]] = {}


async def _cached(key: str, ttl: float, compute):
    now = time.monotonic()
    hit = _CACHE.get(key)
    if hit is not None and hit[0] > now:
        return hit[1]
    value = await compute()
    _CACHE[key] = (now + ttl, value)
    return value


def invalidate_ops_cache() -> None:
    _CACHE.pop("metrics", None)


# ---- metrics ---------------------------------------------------------------

_METRICS_SQL = """
WITH contacted AS (
    SELECT awb FROM timeline_events WHERE event_type = 'MSG_SENT'
    UNION
    SELECT awb FROM conversations WHERE is_active IS TRUE
),
resolved AS (
    SELECT awb FROM shipments
    WHERE status IN ('RESCHEDULED','ADDRESS_UPDATED','PREPAID_SWITCHED','RTO_CONFIRMED')
),
timings AS (
    SELECT r.awb,
           MIN(CASE WHEN e.event_type = 'CONVERSATION_STARTED' THEN e.created_at END) AS started,
           MIN(CASE WHEN e.event_type = 'MSG_SENT' THEN e.created_at END) AS first_msg,
           MIN(CASE WHEN e.event_type = 'TMS_WRITE_OK' THEN e.created_at END) AS wrote
    FROM resolved r
    LEFT JOIN timeline_events e ON e.awb = r.awb
    GROUP BY r.awb
),
durations AS (
    SELECT GREATEST(wrote - COALESCE(started, first_msg), INTERVAL '0') AS span
    FROM timings
    WHERE wrote IS NOT NULL AND COALESCE(started, first_msg) IS NOT NULL
)
SELECT
    (SELECT count(*) FROM contacted),
    (SELECT count(*) FROM resolved),
    (SELECT count(*) FROM shipments WHERE status IN ('RESCHEDULED','ADDRESS_UPDATED','PREPAID_SWITCHED')),
    (SELECT avg(EXTRACT(EPOCH FROM span)) FROM durations),
    (SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY EXTRACT(EPOCH FROM span)) FROM durations)
"""


async def _compute_metrics_uncached(db: AsyncSession) -> dict:
    # One SQL round-trip on Postgres (metrics previously ran 4 queries over
    # every resolved row and its timeline — ~15s against Neon).
    if db.bind is not None and db.bind.dialect.name == "postgresql":
        contacted, resolved, rescued, avg_seconds, median_seconds = (
            await db.execute(text(_METRICS_SQL))
        ).one()
    else:
        # Portable fallback (SQLite in unit tests).
        contacted = await db.scalar(
            select(func.count()).select_from(
                select(TimelineEvent.awb)
                .where(TimelineEvent.event_type == "MSG_SENT")
                .union(select(Conversation.awb).where(Conversation.is_active.is_(True)))
                .subquery()
            )
        ) or 0
        status_rows = (
            await db.execute(
                select(Shipment.status, func.count())
                .where(Shipment.status.in_(RESOLVED_STATUSES))
                .group_by(Shipment.status)
            )
        ).all()
        counts = {s: n for s, n in status_rows}
        resolved = sum(counts.values())
        rescued = sum(counts.get(s, 0) for s in RESCUED_STATUSES)
        durations: list[float] = []
        awbs = [r[0] for r in (
            await db.execute(
                select(Shipment.awb).where(Shipment.status.in_(RESOLVED_STATUSES))
            )
        ).all()]
        if awbs:
            rows = (
                await db.execute(
                    select(
                        TimelineEvent.awb,
                        func.min(case((TimelineEvent.event_type == "CONVERSATION_STARTED", TimelineEvent.created_at), else_=None)),
                        func.min(case((TimelineEvent.event_type == "MSG_SENT", TimelineEvent.created_at), else_=None)),
                        func.min(case((TimelineEvent.event_type == "TMS_WRITE_OK", TimelineEvent.created_at), else_=None)),
                    )
                    .where(TimelineEvent.awb.in_(awbs))
                    .group_by(TimelineEvent.awb)
                )
            ).all()
            for _, started_at, first_msg, wrote_at in rows:
                secs = _seconds_between(started_at or first_msg, wrote_at)
                if secs is not None:
                    durations.append(max(0.0, secs))
        avg_seconds = statistics.fmean(durations) if durations else None
        median_seconds = statistics.median(durations) if durations else None
    # Some AWBs can be resolved by TMS writes without a local conversation
    # (e.g. eval hooks); use max(contacted, resolved) to keep the ratio <= 100%.
    denom = max(int(contacted or 0), int(resolved or 0))
    rescued_pct = round((rescued / denom) * 100, 1) if denom else 0.0
    return {
        "contacted": int(contacted or 0),
        "resolved": int(resolved or 0),
        "rescued_pct": f"{rescued_pct:.1f}",
        "avg_time": _fmt_duration(avg_seconds),
        "median_time": _fmt_duration(median_seconds),
    }


async def _compute_metrics(db: AsyncSession) -> dict:
    return await _cached("metrics", 10.0, lambda: _compute_metrics_uncached(db))


async def _cached_filter_options(db: AsyncSession) -> tuple[list[str], list[str]]:
    return await _cached("filter_options", 120.0, lambda: _filter_options(db))


# ---- queue -----------------------------------------------------------------


async def _query_queue(
    db: AsyncSession,
    status: str | None,
    reason: str | None,
    brand: str | None,
    q: str | None,
) -> tuple[list[Shipment], int]:
    filters = []
    if status:
        filters.append(Shipment.status == status)
    if reason:
        filters.append(Shipment.failure_reason == reason)
    if brand:
        filters.append(Shipment.brand_id == brand)
    if q and q.strip():
        # Prefix match keeps the query index-friendly; exact-ish prefix
        # search is how the AWB list is actually used.
        filters.append(Shipment.awb.ilike(f"{q.strip()}%"))

    stmt = select(Shipment, func.count().over().label("total"))
    for f in filters:
        stmt = stmt.where(f)
    rows = (
        await db.execute(stmt.order_by(Shipment.awb.asc()).limit(100))
    ).all()
    total = int(rows[0][1]) if rows else 0
    return [row[0] for row in rows], total


async def _filter_options(db: AsyncSession) -> tuple[list[str], list[str]]:
    reasons = [
        r
        for r in (
            await db.execute(
                select(Shipment.failure_reason)
                .where(Shipment.failure_reason.is_not(None))
                .distinct()
                .order_by(Shipment.failure_reason)
            )
        ).scalars()
        if r
    ]
    brands = [
        b
        for b in (
            await db.execute(
                select(Shipment.brand_id)
                .where(Shipment.brand_id.is_not(None))
                .distinct()
                .order_by(Shipment.brand_id)
            )
        ).scalars()
        if b
    ]
    return reasons, brands


# ---- customer chat ---------------------------------------------------------


@router.get("/chat/{conversation_id}", response_class=HTMLResponse)
async def chat_page(conversation_id: str, request: Request):
    conv_uuid = _parse_uuid(conversation_id)
    async with _factory(request)() as db:
        conv = await db.get(Conversation, conv_uuid)
        if conv is None:
            raise HTTPException(404, "conversation not found")
        shipment = await db.get(Shipment, conv.awb)
        if shipment is None:
            raise HTTPException(404, "shipment not found")
        messages = await _messages(db, conv.id)
        context = {
            "request": request,
            "conversation": conv,
            "shipment": shipment,
            "messages": messages,
            "brand": shipment.brand_id or "Dellivery",
        }
    return templates.TemplateResponse(request, "chat.html", context)


@router.get("/chat/{conversation_id}/messages", response_class=HTMLResponse)
async def chat_messages(conversation_id: str, request: Request):
    conv_uuid = _parse_uuid(conversation_id)
    async with _factory(request)() as db:
        conv = await db.get(Conversation, conv_uuid)
        if conv is None:
            raise HTTPException(404, "conversation not found")
        messages = await _messages(db, conv.id)
    return templates.TemplateResponse(
        request, "partials/messages.html", {"messages": messages}
    )


@router.post("/chat/{conversation_id}/messages", response_class=HTMLResponse)
async def chat_post_message(
    conversation_id: str,
    request: Request,
    text: str = Form(""),
):
    conv_uuid = _parse_uuid(conversation_id)
    factory = _factory(request)
    body = (text or "").strip()
    async with factory() as db:
        conv = await db.get(Conversation, conv_uuid)
        if conv is None:
            raise HTTPException(404, "conversation not found")
        shipment = await db.get(Shipment, conv.awb)
        if shipment is None:
            raise HTTPException(404, "shipment not found")
        if not body:
            messages = await _messages(db, conv.id)
            return templates.TemplateResponse(
                request, "partials/messages.html", {"messages": messages}
            )

        api_key = conv.tms_api_key or os.environ.get("TMS_API_KEY", "")
        try:
            ndr = await get_ndr_cached(request, api_key, conv.awb)
        except (HTTPException, TMSClientError):
            ndr = None
        async with _tms_client(request, api_key) as client:
            writer = IdempotentWriter(client, db=db, shipment_exists=True)
            await run_turn(
                db,
                conv,
                shipment,
                body,
                llm=request.app.state.llm,
                writer=writer,
                tms_client=client,
                ndr=ndr,
            )
        messages = await _messages(db, conv.id)
    invalidate_ops_cache()
    return templates.TemplateResponse(
        request, "partials/messages.html", {"messages": messages}
    )


# ---- ops console -----------------------------------------------------------


@router.get("/ops", response_class=HTMLResponse)
async def ops_page(request: Request):
    async with _factory(request)() as db:
        metrics = await _compute_metrics(db)
        queue, total = await _query_queue(db, None, None, None, None)
        reasons, brands = await _cached_filter_options(db)
    context = {
        "request": request,
        "metrics": metrics,
        "queue": queue,
        "queue_total": total,
        "reasons": reasons,
        "brands": brands,
        "statuses": ALL_STATUSES,
        "filters": {"status": "", "reason": "", "brand": "", "q": ""},
    }
    return templates.TemplateResponse(request, "ops.html", context)


@router.get("/ops/partials/metrics", response_class=HTMLResponse)
async def ops_metrics(request: Request):
    async with _factory(request)() as db:
        metrics = await _compute_metrics(db)
    return templates.TemplateResponse(
        request, "partials/metrics.html", {"metrics": metrics}
    )


@router.get("/ops/partials/queue", response_class=HTMLResponse)
async def ops_queue(
    request: Request,
    status: str | None = None,
    reason: str | None = None,
    brand: str | None = None,
    q: str | None = None,
):
    status = (status or "").strip() or None
    reason = (reason or "").strip() or None
    brand = (brand or "").strip() or None
    q = (q or "").strip() or None
    async with _factory(request)() as db:
        queue, total = await _query_queue(db, status, reason, brand, q)
    context = {
        "request": request,
        "queue": queue,
        "queue_total": total,
        "filters": {
            "status": status or "",
            "reason": reason or "",
            "brand": brand or "",
            "q": q or "",
        },
    }
    return templates.TemplateResponse(request, "partials/queue.html", context)


@router.get("/ops/shipments/{awb}", response_class=HTMLResponse)
async def ops_shipment_detail(awb: str, request: Request):
    async with _factory(request)() as db:
        context = await _detail_context(request, db, awb)
    return templates.TemplateResponse(request, "partials/detail.html", context)


@router.get("/ops/shipments/{awb}/messages", response_class=HTMLResponse)
async def ops_shipment_messages(awb: str, request: Request):
    async with _factory(request)() as db:
        conv = await _latest_conversation(db, awb)
        messages = await _messages(db, conv.id) if conv is not None else []
    return templates.TemplateResponse(
        request, "partials/messages.html", {"messages": messages}
    )


@router.post("/ops/shipments/{awb}/takeover", response_class=HTMLResponse)
async def ops_takeover(awb: str, request: Request):
    async with _factory(request)() as db:
        shipment = await db.get(Shipment, awb)
        if shipment is None:
            raise HTTPException(404, "shipment not found")
        shipment.human_takeover = not shipment.human_takeover
        event_type = (
            "HUMAN_TAKEOVER_ENABLED" if shipment.human_takeover else "HUMAN_TAKEOVER_RELEASED"
        )
        await log_timeline_event(
            db, awb, event_type, "human_ops", {"human_takeover": shipment.human_takeover},
            commit=False,
        )
        await db.commit()
        context = await _detail_context(request, db, awb)
    invalidate_ops_cache()
    return templates.TemplateResponse(request, "partials/detail.html", context)


@router.post("/ops/shipments/{awb}/reply", response_class=HTMLResponse)
async def ops_reply(awb: str, request: Request, text: str = Form("")):
    body = (text or "").strip()
    async with _factory(request)() as db:
        shipment = await db.get(Shipment, awb)
        if shipment is None:
            raise HTTPException(404, "shipment not found")
        conv = await _latest_conversation(db, awb)
        if conv is None:
            conv = Conversation(awb=awb, channel="web")
            db.add(conv)
            await db.flush()
        if body:
            db.add(Message(conversation_id=conv.id, sender="human_ops", text=body))
            await log_timeline_event(
                db, awb, "HUMAN_MSG_SENT", "human_ops",
                {"conversation_id": str(conv.id)}, commit=False,
            )
            await db.commit()
        messages = await _messages(db, conv.id)
    invalidate_ops_cache()
    return templates.TemplateResponse(
        request, "partials/messages.html", {"messages": messages}
    )


@router.post("/ops/shipments/{awb}/start-chat", response_class=HTMLResponse)
async def ops_start_chat(awb: str, request: Request):
    async with _factory(request)() as db:
        shipment = await db.get(Shipment, awb)
        if shipment is None:
            raise HTTPException(404, "shipment not found")
        conv = await _latest_conversation(db, awb)
        if conv is None:
            conv = Conversation(awb=awb, channel="web", language="en")
            db.add(conv)
            await db.flush()
            opening = opening_message(
                shipment.failure_reason, shipment.brand_id, conv.language
            )
            db.add(Message(conversation_id=conv.id, sender="agent", text=opening))
            await log_timeline_event(
                db, awb, "CONVERSATION_STARTED", "agent",
                {
                    "failure_reason": shipment.failure_reason,
                    "language": conv.language,
                    "channel": "web",
                },
                commit=False,
            )
            await log_timeline_event(
                db, awb, "MSG_SENT", "agent",
                {"language": conv.language, "kind": "opening"}, commit=False,
            )
            await db.commit()
        context = await _detail_context(request, db, awb)
    invalidate_ops_cache()
    return templates.TemplateResponse(request, "partials/detail.html", context)
