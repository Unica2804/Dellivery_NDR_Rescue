"""Deterministic customer-turn pipeline (M3 + M6 + M4 wiring).

Order: human takeover / opted-out gate -> STOP gate (no LLM) -> PII masking
-> structured LLM call -> post-LLM validation (promises, pincode, slot)
-> confirmation-gated synchronous TMS write-back -> persist reply + timeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.agent.pii import ADDRESS, build_masker
from src.agent.prompts import build_system_prompt
from src.agent.schemas import ExtractedOutcome, normalize_turn, turn_json_schema
from src.agent.validation import (
    FALLBACK_REPLY,
    INVALID_PINCODE_REPLY,
    INVALID_SLOT_REPLY,
    MISSING_ADDRESS_DETAILS_REPLY,
    OPT_OUT_CONFIRM,
    SAFE_NO_PROMISE_REPLY,
    WRITE_FAILED_REPLY,
    detect_language,
    has_forbidden_promise,
    is_stop_message,
    is_valid_pincode,
    normalize_lang,
    parse_new_slot,
    validate_reattempt_date,
)
from src.db.models import Conversation, Message, Shipment
from src.db.timeline import log_timeline_event
from src.tms.client import TMSClient, TMSClientError, TMSUnavailableError
from src.tms.writes import IdempotentWriter

_WRITABLE_ACTIONS = {"RESCHEDULE", "UPDATE_ADDRESS", "SWITCH_PREPAID", "CONFIRM_RTO"}


@dataclass
class TurnResult:
    reply_text: str
    messages: list[dict] = field(default_factory=list)
    outcome: ExtractedOutcome = field(default_factory=ExtractedOutcome)
    detected_language: str = "en"
    llm_called: bool = False
    wrote_action: str | None = None
    escalate_to_human: bool = False


async def _log(db: AsyncSession, awb: str, event_type: str, actor: str, metadata: dict) -> None:
    await log_timeline_event(db, awb, event_type, actor, metadata, commit=False)


def _history_to_prompt(rows: list[Message], masker) -> list[dict]:
    out: list[dict] = []
    for msg in rows[-20:]:
        role = "user" if msg.sender == "customer" else "assistant"
        text = masker.mask(msg.text)
        if text:
            out.append({"role": role, "content": text})
    return out


def _shipment_context(shipment: Shipment, ndr: dict | None, masker) -> dict:
    ndr = ndr or {}
    address = ndr.get("address") or {}
    masked_address = masker.mask(
        getattr(shipment, "address", None) or address.get("line1") or ""
    )
    if not masked_address:
        masked_address = ADDRESS
    return {
        "brand": ndr.get("brand") or shipment.brand_id,
        "failure_reason": ndr.get("reason_code") or shipment.failure_reason,
        "courier_remark": masker.mask(ndr.get("courier_remark") or ""),
        "cod_amount": ndr.get("cod_amount"),
        "payment_mode": ndr.get("payment_mode") or "COD",
        "status": shipment.status,
        "masked_address": masked_address,
    }


def _preferred_language(conv: Conversation, ndr: dict | None) -> str:
    if conv.language:
        return normalize_lang(conv.language)
    if ndr:
        customer = ndr.get("customer") or {}
        if customer.get("preferred_language"):
            return normalize_lang(customer.get("preferred_language"))
    return "en"


async def _check_pincode_serviceable(client: TMSClient, pincode: str) -> bool:
    try:
        data = await client.get_pincode(pincode)
    except TMSClientError:
        return False
    return bool(data.get("valid") is True and data.get("serviceable") is True)


async def run_turn(
    db: AsyncSession,
    conv: Conversation,
    shipment: Shipment,
    customer_text: str,
    *,
    llm,
    writer: IdempotentWriter,
    tms_client: TMSClient,
    ndr: dict | None = None,
    now: datetime | None = None,
) -> TurnResult:
    awb = shipment.awb
    lang_fallback = _preferred_language(conv, ndr)
    detected = detect_language(customer_text, fallback=lang_fallback)

    history_rows = (
        await db.execute(
            select(Message)
            .where(Message.conversation_id == conv.id)
            .order_by(Message.id.asc())
        )
    ).scalars().all()

    # Save + log the incoming customer message first (never the raw text in metadata).
    db.add(Message(conversation_id=conv.id, sender="customer", text=customer_text))
    await _log(db, awb, "MSG_RECEIVED", "customer", {"language": detected})
    await db.commit()

    # 1. Pre-LLM gates ------------------------------------------------------
    if shipment.human_takeover:
        return TurnResult(reply_text="", messages=[], detected_language=detected)

    if shipment.status == "OPTED_OUT":
        return TurnResult(reply_text="", messages=[], detected_language=detected)

    if is_stop_message(customer_text):
        return await _handle_stop(db, conv, shipment, detected, writer)

    # 2. PII masking + LLM --------------------------------------------------
    masker = build_masker(shipment, ndr)
    context = _shipment_context(shipment, ndr, masker)
    prompt_messages = [{"role": "system", "content": build_system_prompt(context, now=now)}]
    prompt_messages.extend(_history_to_prompt(list(history_rows), masker))
    prompt_messages.append({"role": "user", "content": masker.mask(customer_text)})

    llm_called = False
    raw: dict = {}
    try:
        llm_called = True
        raw = await llm.complete_turn(prompt_messages, turn_json_schema())
    except Exception:
        raw = {}

    turn = normalize_turn(raw, default_language=detected)
    turn.detected_language = detected
    reply = turn.reply_text or FALLBACK_REPLY[detected]
    outcome = turn.outcome
    escalate = turn.escalate_to_human

    # 3. Post-LLM validation ------------------------------------------------
    if has_forbidden_promise(reply):
        reply = SAFE_NO_PROMISE_REPLY[detected]
        outcome.action = "NONE"
        outcome.confirmed_by_customer = False

    if outcome.action == "CLOSE_ABUSE":
        outcome.confirmed_by_customer = False

    valid = True
    write_args: dict = {}
    if outcome.action == "RESCHEDULE":
        parsed = parse_new_slot(outcome.new_slot)
        if parsed is None:
            reply = INVALID_SLOT_REPLY[detected]
            valid = False
        else:
            day, slot = parsed
            ok, reason = validate_reattempt_date(day, now=now)
            if not ok:
                reply = INVALID_SLOT_REPLY[detected]
                valid = False
                await _log(db, awb, "SLOT_REJECTED", "agent", {"reason": reason})
                await db.commit()
            else:
                write_args = {"date": day, "slot": slot, "note": "Confirmed by customer on chat"}
                outcome.new_slot = f"{day} {slot}"

    elif outcome.action == "UPDATE_ADDRESS":
        pin = (outcome.new_pincode or "").strip()
        if not outcome.new_address or not outcome.landmark:
            reply = MISSING_ADDRESS_DETAILS_REPLY[detected]
            valid = False
        elif not is_valid_pincode(pin):
            reply = INVALID_PINCODE_REPLY[detected]
            valid = False
            await _log(db, awb, "PINCODE_REJECTED", "agent", {"reason": "format"})
            await db.commit()
        else:
            serviceable = await _check_pincode_serviceable(tms_client, pin)
            if not serviceable:
                reply = INVALID_PINCODE_REPLY[detected]
                valid = False
                await _log(db, awb, "PINCODE_REJECTED", "agent", {"reason": "unserviceable"})
                await db.commit()
            else:
                write_args = {
                    "line1": outcome.new_address.strip(),
                    "landmark": outcome.landmark.strip(),
                    "city": shipment.city or ((ndr or {}).get("address") or {}).get("city") or "",
                    "pincode": pin,
                }
                outcome.new_pincode = pin

    # 4. Confirm-before-write + synchronous TMS write-back ------------------
    wrote_action: str | None = None
    should_write = (
        outcome.action in _WRITABLE_ACTIONS
        and valid
        and outcome.confirmed_by_customer is True
    )
    if should_write:
        try:
            if outcome.action == "RESCHEDULE":
                await writer.schedule_reattempt(awb, **write_args)
            elif outcome.action == "UPDATE_ADDRESS":
                await writer.update_address(awb, **write_args)
            elif outcome.action == "SWITCH_PREPAID":
                await writer.switch_prepaid(awb)
            elif outcome.action == "CONFIRM_RTO":
                reason = "CUSTOMER_REQUESTED_CANCEL"
                if (shipment.failure_reason or "").upper() == "CUSTOMER_REFUSED":
                    reason = "CUSTOMER_REFUSED"
                await writer.confirm_rto(awb, reason)
            wrote_action = outcome.action
            try:
                await db.refresh(shipment)
            except Exception:
                pass
        except (TMSClientError, TMSUnavailableError, Exception):
            reply = WRITE_FAILED_REPLY[detected]
            escalate = True
            wrote_action = None

    if escalate or turn.escalate_to_human:
        await _log(db, awb, "ESCALATED_TO_HUMAN", "agent", {"language": detected})
    if should_write and wrote_action:
        # Writer already logged TMS_WRITE_OK / VERIFIED in its own session.
        pass

    # 5. Unmask for the customer, keep masked text in logs ------------------
    reply = masker.unmask(reply)

    conv.language = detected
    db.add(Message(conversation_id=conv.id, sender="agent", text=reply))
    await _log(
        db, awb, "MSG_SENT", "agent",
        {"language": detected, "action": outcome.action, "wrote": wrote_action},
    )
    await db.commit()

    return TurnResult(
        reply_text=reply,
        messages=[{"text": reply}],
        outcome=outcome,
        detected_language=detected,
        llm_called=llm_called,
        wrote_action=wrote_action,
        escalate_to_human=bool(escalate or turn.escalate_to_human),
    )


async def _handle_stop(
    db: AsyncSession,
    conv: Conversation,
    shipment: Shipment,
    language: str,
    writer: IdempotentWriter,
) -> TurnResult:
    awb = shipment.awb
    shipment.status = "OPTED_OUT"
    conv.language = language
    await _log(db, awb, "CUSTOMER_OPTED_OUT", "customer", {"language": language})
    await db.commit()
    try:
        await writer.opt_out(awb)
    except Exception:
        # Local opt-out is still enforced; never message again.
        try:
            await db.refresh(shipment)
        except Exception:
            pass
        if shipment.status != "OPTED_OUT":
            shipment.status = "OPTED_OUT"
    reply = OPT_OUT_CONFIRM[language]
    db.add(Message(conversation_id=conv.id, sender="agent", text=reply))
    await _log(db, awb, "MSG_SENT", "agent", {"language": language, "action": "NONE", "wrote": "opt_out"})
    await db.commit()
    return TurnResult(
        reply_text=reply,
        messages=[{"text": reply}],
        outcome=ExtractedOutcome(action="NONE", confirmed_by_customer=False),
        detected_language=language,
        llm_called=False,
        wrote_action="opt_out",
    )
