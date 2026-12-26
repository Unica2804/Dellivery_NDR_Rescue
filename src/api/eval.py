"""Automated eval hooks (gated by ENABLE_EVAL_HOOKS=true).

POST /api/eval/conversations
POST /api/eval/conversations/{id}/messages

Every turn uses the request/conversation TMS key (not the default .env key)
and awaits the idempotent TMS write-back before returning.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from src.agent.orchestrator import run_turn
from src.agent.prompts import opening_message
from src.agent.validation import normalize_lang
from src.db.models import Conversation, Message, Shipment
from src.db.timeline import log_timeline_event
from src.tms.client import TMSClient, TMSClientError
from src.tms.writes import IdempotentWriter

router = APIRouter(prefix="/api/eval", tags=["eval"])


class StartConversationRequest(BaseModel):
    awb: str
    tms_api_key: str


class IncomingMessageRequest(BaseModel):
    text: str


def _factory(app):
    factory = app.state.session_factory
    if factory is None:
        raise HTTPException(500, "database is not configured")
    return factory


def _tms_client(request: Request, api_key: str) -> TMSClient:
    base_url = os.environ.get("TMS_BASE_URL", "https://d2fx6o52qv8n2b.cloudfront.net")
    transport = getattr(request.app.state, "tms_transport", None)
    limiter = None
    if transport is None and os.environ.get("TMS_SHARED_LIMITER", "").lower() in {"1", "true", "yes"}:
        from src.db.rate_limit import DatabaseRateLimiter
        limiter = getattr(request.app.state, "shared_tms_limiter", None)
        if limiter is None:
            limiter = DatabaseRateLimiter(_factory(request.app))
            request.app.state.shared_tms_limiter = limiter
    return TMSClient(base_url, api_key, transport=transport, rate_limiter=limiter)


def _llm(request: Request):
    return request.app.state.llm


async def get_ndr_cached(request: Request, api_key: str, awb: str) -> dict | None:
    """Cache the NDR per (api_key, awb) for 120s; the TMS is rate-limited to
    30 req/min and flaky, and the NDR payload rarely changes mid-conversation."""
    cache = getattr(request.app.state, "ndr_cache", None)
    if cache is None:
        cache = request.app.state.ndr_cache = {}
    key = (api_key, awb)
    now = time.monotonic()
    entry = cache.get(key)
    if entry is not None and entry[0] > now:
        return entry[1]
    lock = cache.setdefault("__lock__", asyncio.Lock())
    async with lock:
        entry = cache.get(key)
        if entry is not None and entry[0] > now:
            return entry[1]
        async with _tms_client(request, api_key) as client:
            ndr = await fetch_ndr(client, awb)
        cache[key] = (now + 120.0, ndr)
        return ndr


async def fetch_ndr(client: TMSClient, awb: str) -> dict | None:
    """GET /v1/ndr?awb=... returns {data: [ndr]} in the sandbox; tolerate
    a bare object shape as well."""
    try:
        data = await client.request("GET", "/v1/ndr", params={"awb": awb})
    except TMSClientError as exc:
        if exc.status_code and 400 <= exc.status_code < 500:
            return None
        raise HTTPException(502, f"TMS read failed: {exc}") from exc
    items = data.get("data")
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict) and item.get("awb") == awb:
                return item
        return items[0] if items else None
    if isinstance(items, dict):
        return items
    if data.get("awb") == awb:
        return data
    return None


async def upsert_shipment(db: AsyncSession, ndr: dict) -> Shipment:
    awb = ndr["awb"]
    customer = ndr.get("customer") or {}
    address = ndr.get("address") or {}
    shipment = await db.get(Shipment, awb)
    if shipment is None:
        shipment = Shipment(awb=awb, status="OPEN")
        db.add(shipment)
    shipment.brand_id = ndr.get("brand") or shipment.brand_id
    shipment.failure_reason = ndr.get("reason_code") or shipment.failure_reason
    shipment.customer_name = customer.get("name") or shipment.customer_name
    shipment.customer_phone = customer.get("phone") or shipment.customer_phone
    shipment.address = address.get("line1") or shipment.address
    shipment.city = address.get("city") or shipment.city
    shipment.pincode = address.get("pincode") or shipment.pincode
    return shipment


@router.post("/conversations")
async def start_conversation(req: StartConversationRequest, request: Request):
    factory = _factory(request.app)
    ndr = await get_ndr_cached(request, req.tms_api_key, req.awb)
    if ndr is None:
        raise HTTPException(404, f"AWB {req.awb} not found in TMS")

    async with factory() as db:
        shipment = await upsert_shipment(db, ndr)
        # Flush before inserting a child conversation: Postgres enforces the FK
        # (SQLite in unit tests does not), and a fresh tenant AWB has no row yet.
        await db.flush()
        conv = Conversation(awb=req.awb, tms_api_key=req.tms_api_key, channel="web")
        db.add(conv)
        await db.flush()

        preferred = normalize_lang((ndr.get("customer") or {}).get("preferred_language"))
        conv.language = preferred
        brand = ndr.get("brand") or shipment.brand_id
        reason = ndr.get("reason_code") or shipment.failure_reason
        opening = opening_message(reason, brand, preferred)
        db.add(Message(conversation_id=conv.id, sender="agent", text=opening))
        await log_timeline_event(
            db, req.awb, "CONVERSATION_STARTED", "agent",
            {"failure_reason": reason, "language": preferred, "channel": "eval"},
            commit=False,
        )
        await log_timeline_event(
            db, req.awb, "MSG_SENT", "agent",
            {"language": preferred, "kind": "opening"},
            commit=False,
        )
        await db.commit()
        return {
            "conversation_id": str(conv.id),
            "messages": [{"text": opening}],
        }


@router.post("/conversations/{conversation_id}/messages")
async def post_message(conversation_id: str, req: IncomingMessageRequest, request: Request):
    try:
        conv_uuid = uuid.UUID(conversation_id)
    except ValueError as exc:
        raise HTTPException(404, "conversation not found") from exc
    factory = _factory(request.app)

    async with factory() as db:
        conv = await db.get(Conversation, conv_uuid)
        if conv is None:
            raise HTTPException(404, "conversation not found")
        shipment = await db.get(Shipment, conv.awb)
        if shipment is None:
            raise HTTPException(404, "shipment not found")
        api_key = conv.tms_api_key or os.environ.get("TMS_API_KEY", "")

        try:
            ndr = await get_ndr_cached(request, api_key, conv.awb)
        except HTTPException:
            ndr = None
        async with _tms_client(request, api_key) as client:
            writer = IdempotentWriter(client, db=db, shipment_exists=True)
            result = await run_turn(
                db, conv, shipment, req.text,
                llm=_llm(request),
                writer=writer,
                tms_client=client,
                ndr=ndr,
            )
        return {"messages": result.messages}
