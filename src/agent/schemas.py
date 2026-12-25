"""Structured LLM output (M3): one call returns both the customer-facing
reply and the machine-readable outcome. The backend never guesses intent."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

ActionType = Literal[
    "NONE",
    "RESCHEDULE",
    "UPDATE_ADDRESS",
    "SWITCH_PREPAID",
    "CONFIRM_RTO",
    "CLOSE_ABUSE",
]
LanguageType = Literal["en", "hi", "hinglish", "ta"]


class ExtractedOutcome(BaseModel):
    action: ActionType = "NONE"
    new_slot: Optional[str] = None  # e.g. "2026-12-24 afternoon"
    new_address: Optional[str] = None
    new_pincode: Optional[str] = None
    landmark: Optional[str] = None
    confirmed_by_customer: bool = False


class AgentTurnResponse(BaseModel):
    detected_language: LanguageType = "en"
    reply_text: str = ""
    outcome: ExtractedOutcome = Field(default_factory=ExtractedOutcome)
    escalate_to_human: bool = False


_ACTION_ALIASES = {
    "RESCHEDULE": "RESCHEDULE",
    "REATTEMPT": "RESCHEDULE",
    "RESCHEDULE_DELIVERY": "RESCHEDULE",
    "UPDATE_ADDRESS": "UPDATE_ADDRESS",
    "ADDRESS_UPDATE": "UPDATE_ADDRESS",
    "CHANGE_ADDRESS": "UPDATE_ADDRESS",
    "SWITCH_PREPAID": "SWITCH_PREPAID",
    "PREPAID": "SWITCH_PREPAID",
    "CONFIRM_RTO": "CONFIRM_RTO",
    "RTO": "CONFIRM_RTO",
    "CANCEL": "CONFIRM_RTO",
    "CANCEL_ORDER": "CONFIRM_RTO",
    "CLOSE_ABUSE": "CLOSE_ABUSE",
    "ABUSE": "CLOSE_ABUSE",
    "CLOSE": "CLOSE_ABUSE",
    "CLOSE_POLITELY": "CLOSE_ABUSE",
    "NONE": "NONE",
    "REDIRECT": "NONE",
    "NO_PROMISE": "NONE",
    "OPT_OUT": "NONE",
}

_LANG_ALIASES = {
    "en": "en",
    "english": "en",
    "eng": "en",
    "hi": "hi",
    "hindi": "hi",
    "devanagari": "hi",
    "हिंदी": "hi",
    "हिन्दी": "hi",
    "hinglish": "hinglish",
    "roman hindi": "hinglish",
    "roman_hindi": "hinglish",
    "romanized hindi": "hinglish",
    "hindi roman": "hinglish",
    "ta": "ta",
    "tamil": "ta",
    "தமிழ்": "ta",
}


def _coerce_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1", "haan", "ha", "हाँ", "ஆம்"}
    return bool(value)


def normalize_language(value, default: str = "en") -> str:
    if not isinstance(value, str):
        return default
    return _LANG_ALIASES.get(value.strip().lower(), default)


def normalize_turn(raw: dict, *, default_language: str | None = None) -> AgentTurnResponse:
    """Coerce untrusted LLM JSON into a valid AgentTurnResponse.

    Free-tier models do not always honour enums ("hindi", "confirmed"), so
    map aliases and fall back to safe NONE instead of trusting the model.
    """
    if not isinstance(raw, dict):
        raw = {}
    outcome_raw = raw.get("outcome") if isinstance(raw.get("outcome"), dict) else {}
    action_raw = str(outcome_raw.get("action") or "NONE").strip().upper()
    action = _ACTION_ALIASES.get(action_raw, "NONE")

    outcome = ExtractedOutcome(
        action=action,
        new_slot=_clean_str(outcome_raw.get("new_slot")),
        new_address=_clean_str(outcome_raw.get("new_address")),
        new_pincode=_clean_str(outcome_raw.get("new_pincode")),
        landmark=_clean_str(outcome_raw.get("landmark")),
        confirmed_by_customer=_coerce_bool(outcome_raw.get("confirmed_by_customer", False)),
    )
    if outcome.new_address and not outcome.new_pincode:
        import re

        m = re.search(r"\b([1-9][0-9]{5})\b", outcome.new_address)
        if m:
            outcome.new_pincode = m.group(1)

    lang = normalize_language(
        raw.get("detected_language"), default=default_language or "en"
    )
    return AgentTurnResponse(
        detected_language=lang,
        reply_text=str(raw.get("reply_text") or "").strip(),
        outcome=outcome,
        escalate_to_human=_coerce_bool(raw.get("escalate_to_human", False)),
    )


def _clean_str(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def turn_json_schema() -> dict:
    return AgentTurnResponse.model_json_schema()
