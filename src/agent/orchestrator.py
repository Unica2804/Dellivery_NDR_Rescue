"""Adaptive customer-turn pipeline (M3 + M6 + M4 wiring).

Order: human takeover / opted-out gate -> STOP gate (no LLM) -> PII masking
-> stateful deterministic context parser + structured LLM call -> post-LLM
validation (promises, pincode, slot) -> confirmation-gated synchronous TMS
write-back -> persist reply, conversation state + timeline.

Deterministic state carries proposals across turns so a free-tier LLM losing
context never silently drops a confirmed outcome; the LLM supplies natural,
language-adaptive wording and resolves ambiguous turns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import re

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.agent.context import (
    Decision,
    classify_turn,
)
from src.agent.pii import ADDRESS, build_masker
from src.agent.prompts import build_system_prompt, contextual_fallback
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
from src.tms.client import TMSClient, TMSClientError
from src.tms.writes import IdempotentWriter

_WRITABLE_ACTIONS = {"RESCHEDULE", "UPDATE_ADDRESS", "SWITCH_PREPAID", "CONFIRM_RTO"}
_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

_CONFIRMATION_REPLY = {
    "en": {
        "RESCHEDULE": "Confirmed! Your delivery has been rescheduled.",
        "UPDATE_ADDRESS": "Confirmed! Your delivery address has been updated.",
        "SWITCH_PREPAID": "Confirmed! We have switched your order to online payment and sent the payment link.",
        "CONFIRM_RTO": "Confirmed! Your order has been cancelled and marked for return.",
    },
    "hinglish": {
        "RESCHEDULE": "Confirm ho gaya! Aapki delivery dobara schedule ho gayi hai.",
        "UPDATE_ADDRESS": "Confirm ho gaya! Aapka address update ho gaya hai.",
        "SWITCH_PREPAID": "Confirm ho gaya! Order online payment mein badal gaya hai aur payment link bhej diya gaya hai.",
        "CONFIRM_RTO": "Confirm ho gaya! Aapka order cancel karke return mark kar diya gaya hai.",
    },
    "hi": {
        "RESCHEDULE": "पुष्टि हो गई! आपकी डिलीवरी दोबारा तय हो गई है।",
        "UPDATE_ADDRESS": "पुष्टि हो गई! आपका पता अपडेट हो गया है।",
        "SWITCH_PREPAID": "पुष्टि हो गई! ऑर्डर ऑनलाइन भुगतान में बदल दिया गया है और payment link भेज दिया गया है।",
        "CONFIRM_RTO": "पुष्टि हो गई! आपका ऑर्डर रद्द कर वापस करने के लिए चिह्नित कर दिया गया है।",
    },
    "ta": {
        "RESCHEDULE": "உறுதிப்படுத்தப்பட்டது! உங்கள் டெலிவரி மீண்டும் திட்டமிடப்பட்டுள்ளது.",
        "UPDATE_ADDRESS": "உறுதிப்படுத்தப்பட்டது! உங்கள் முகவரி புதுப்பிக்கப்பட்டுள்ளது.",
        "SWITCH_PREPAID": "உறுதிப்படுத்தப்பட்டது! ஆர்டர் ஆன்லைன் பணத்திற்கு மாற்றப்பட்டு பண இணைப்பு அனுப்பப்பட்டுள்ளது.",
        "CONFIRM_RTO": "உறுதிப்படுத்தப்பட்டது! உங்கள் ஆர்டர் ரத்து செய்யப்பட்டு திருப்பி அனுப்ப தயாராக உள்ளது.",
    },
}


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


def _last_agent_text(rows: list[Message]) -> str | None:
    for msg in reversed(rows):
        if msg.sender in ("agent", "human_ops"):
            return msg.text[:400]
    return None


def _shipment_context(shipment: Shipment, ndr: dict | None, masker, state: dict | None,
                      last_agent_text: str | None) -> dict:
    ndr = ndr or {}
    address = ndr.get("address") or {}
    masked_address = masker.mask(
        getattr(shipment, "address", None) or address.get("line1") or ""
    )
    if not masked_address:
        masked_address = ADDRESS
    state = state or {}
    pending = state.get("pending_action")
    pending_payload = state.get("pending_payload") or {}
    return {
        "brand": ndr.get("brand") or shipment.brand_id,
        "failure_reason": ndr.get("reason_code") or shipment.failure_reason,
        "courier_remark": masker.mask(ndr.get("courier_remark") or ""),
        "cod_amount": ndr.get("cod_amount"),
        "payment_mode": ndr.get("payment_mode") or "COD",
        "status": shipment.status,
        "masked_address": masked_address,
        "pending_proposal": f"{pending} {pending_payload}" if pending else "none",
        "last_agent_text": last_agent_text or "none",
    }


def _preferred_language(conv: Conversation, ndr: dict | None) -> str:
    if conv.language:
        return normalize_lang(conv.language)
    if ndr:
        customer = ndr.get("customer") or {}
        if customer.get("preferred_language"):
            return normalize_lang(customer.get("preferred_language"))
    return "en"


def _reply_fits_language(text: str, lang: str) -> bool:
    if not text:
        return False
    has_tamil = bool(_TAMIL_RE.search(text))
    has_devanagari = bool(_DEVANAGARI_RE.search(text))
    if lang == "ta":
        return has_tamil
    if lang == "hi":
        return has_devanagari
    return not has_tamil and not has_devanagari


async def _check_pincode_serviceable(client: TMSClient, pincode: str) -> bool:
    try:
        data = await client.get_pincode(pincode)
    except TMSClientError:
        return False
    return bool(data.get("valid") is True and data.get("serviceable") is True)


def _outcome_from_decision(decision: Decision, state: dict | None = None) -> ExtractedOutcome:
    payload = decision.payload or (state or {}).get("pending_payload") or {}
    return ExtractedOutcome(
        action=decision.action if decision.action != "CLOSE_ABUSE" else "NONE",
        new_slot=(f"{payload['date']} {payload['slot']}"
                  if payload.get("date") and payload.get("slot") else None),
        new_address=payload.get("line1"),
        new_pincode=payload.get("pincode"),
        landmark=payload.get("landmark"),
        confirmed_by_customer=decision.kind in ("confirmation", "pincode_fix"),
    )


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
    state = conv.state or {}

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

    # 1. Pre-LLM gates ------------------------------------------------------
    if shipment.human_takeover or shipment.status == "OPTED_OUT":
        return TurnResult(reply_text="", messages=[], detected_language=detected)

    if is_stop_message(customer_text):
        return await _handle_stop(db, conv, shipment, detected, writer)

    # 2. Stateful deterministic context ------------------------------------
    decision = classify_turn(
        customer_text, language=detected, state=state,
        last_agent_text=_last_agent_text(list(history_rows)), now=now,
    )

    # 3. PII masking + structured LLM (natural wording / ambiguous turns) ---
    masker = build_masker(shipment, ndr)
    context = _shipment_context(
        shipment, ndr, masker, state, _last_agent_text(list(history_rows))
    )
    prompt_messages = [{"role": "system", "content": build_system_prompt(context, now=now)}]
    prompt_messages.extend(_history_to_prompt(list(history_rows), masker))
    prompt_messages.append({"role": "user", "content": masker.mask(customer_text)})

    llm_called = False
    raw: dict = {}
    # A deterministic confirmation or pincode fix needs no LLM to act; the
    # confirmation reply is deterministic and safe.
    need_llm = decision.kind not in ("confirmation", "pincode_fix")
    if need_llm:
        try:
            llm_called = True
            raw = await llm.complete_turn(prompt_messages, turn_json_schema())
        except Exception:
            raw = {}

    turn = normalize_turn(raw, default_language=detected)
    turn.detected_language = detected
    outcome = _outcome_from_decision(decision, state) if decision.kind != "ambiguous" else turn.outcome
    escalate = turn.escalate_to_human
    reply = turn.reply_text if need_llm else ""

    if not reply:
        if decision.kind == "confirmation":
            reply = _CONFIRMATION_REPLY[detected].get(decision.action, "")
        elif decision.kind == "pincode_fix":
            reply = _CONFIRMATION_REPLY[detected]["UPDATE_ADDRESS"]
        else:
            reason = (ndr or {}).get("reason_code") or shipment.failure_reason
            reply = contextual_fallback(reason, detected) or FALLBACK_REPLY[detected]

    # Prefer deterministic, state-aware wording for proposals and rejections,
    # unless the LLM gave a safe, language-matching reply on an ambiguous turn.
    if decision.reply and (
        decision.kind in ("invalid_pincode", "invalid_slot")
        or not _reply_fits_language(reply, detected)
        or has_forbidden_promise(reply)
        or decision.kind == "proposal"
    ):
        reply = decision.reply

    # 4. Post-LLM validation ------------------------------------------------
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
        else:
            serviceable = await _check_pincode_serviceable(tms_client, pin)
            if not serviceable:
                reply = INVALID_PINCODE_REPLY[detected]
                valid = False
                await _log(db, awb, "PINCODE_REJECTED", "agent", {"reason": "unserviceable"})
            else:
                write_args = {
                    "line1": outcome.new_address.strip(),
                    "landmark": outcome.landmark.strip(),
                    "city": shipment.city or ((ndr or {}).get("address") or {}).get("city") or "",
                    "pincode": pin,
                }
                outcome.new_pincode = pin

    # 5. Update conversation state (pending proposal across turns) -----------
    if decision.kind == "proposal" and outcome.action in _WRITABLE_ACTIONS:
        conv.state = {"pending_action": outcome.action, "pending_payload": write_args or {
            "line1": outcome.new_address, "landmark": outcome.landmark,
            "pincode": outcome.new_pincode, "date": (parse_new_slot(outcome.new_slot) or (None, None))[0],
            "slot": (parse_new_slot(outcome.new_slot) or (None, None))[1],
        }}
    elif decision.kind == "invalid_pincode" and decision.payload.get("line1"):
        conv.state = {
            "pending_action": "UPDATE_ADDRESS",
            "pending_payload": {
                "line1": decision.payload["line1"],
                "landmark": decision.payload.get("landmark"),
            },
        }
    elif decision.kind in ("confirmation", "pincode_fix"):
        conv.state = None

    # Safety / non-delivery categories are always decided deterministically.
    # The LLM is still called with masked prompts for consistent logging, but
    # its outcome is discarded so no write-back can ever occur.
    if decision.kind in ("abuse", "no_promise", "redirect"):
        outcome = ExtractedOutcome()
        conv.state = None
        reply = decision.reply or SAFE_NO_PROMISE_REPLY[detected]

    # A confirmation is only valid if there was a concrete proposal to confirm.
    if decision.kind == "ambiguous" and not state.get("pending_action"):
        outcome.confirmed_by_customer = False

    # 6. Confirm-before-write + synchronous TMS write-back ------------------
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
            conv.state = None
            try:
                await db.refresh(shipment)
            except Exception:
                pass
        except (TMSClientError, Exception):
            reply = WRITE_FAILED_REPLY[detected]
            escalate = True
            wrote_action = None

    if escalate or turn.escalate_to_human:
        await _log(db, awb, "ESCALATED_TO_HUMAN", "agent", {"language": detected})

    # 7. Unmask for the customer, keep masked text in logs ------------------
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
    conv.state = None
    await _log(db, awb, "CUSTOMER_OPTED_OUT", "customer", {"language": language})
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
