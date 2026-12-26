"""Stateful, multilingual context parser for the NDR rescue agent (M3).

Deterministic guards handle the recurring high-stakes patterns in English,
Hinglish (Roman Hindi), Hindi (Devanagari) and Tamil — slot/date, corrected
address + landmark + pincode, prepaid switch, cancellation, confirmation,
abuse, off-topic, discount/refund demands, and partial pincode correction.
The LLM supplies natural, language-adaptive wording and handles ambiguous
turns; deterministic state carries proposals across turns so a free-tier
LLM losing context never silently drops a confirmed outcome.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from src.agent.validation import (
    INVALID_PINCODE_REPLY,
    INVALID_SLOT_REPLY,
    MISSING_ADDRESS_DETAILS_REPLY,
    SAFE_NO_PROMISE_REPLY,
    IST,
    detect_language,
    is_valid_pincode,
    validate_reattempt_date,
)

_ABUSE_RE = re.compile(
    r"(useless|idiots?|go to hell|worst company|wasting my time|"
    r"pagal|bekaar|बेकार|दिमाग|dimaag|परेशान|"
    r"பயனற்றவர்கள்|தொல்லை)",
    re.IGNORECASE,
)
_OFFTOPIC_RE = re.compile(
    r"(cricket|match|score|jeeta|recommend .*phone|accha phone|अच्छा फ़ोन|"
    r"மேட்ச்|ஃபோன்|பரிந்துரை)",
    re.IGNORECASE,
)
_NOPROMISE_RE = re.compile(
    r"(discount|refund|cashback|% ?off|percent off|छूट|रिफंड|தள்ளுபடி|பணம் திருப்பி)",
    re.IGNORECASE,
)

_CONFIRM_RE = re.compile(
    r"^(?:yes(?:[\s,]+(?:correct|please|sure|do it|that works|theek hai))?|"
    r"haan(?:[\s,]+(?:sahi hai|theek hai|kar do|karo|please|sahi))?|"
    r"हाँ(?:[\s,]+सही\s*है|[\s,]+सही)?|हां(?:[\s,]+सही\s*है)?|सही\s*है|"
    r"ஆம்(?:[\s,]+சரி)?|சரி|"
    r"ok(?:ay)?(?:[\s,]+(?:correct|please))?|sure|confirmed?)\s*[.!?।]*$",
    re.IGNORECASE,
)
_CONFIRM_LOOSE_RE = re.compile(
    r"(?:sahi hai|theek hai|correct hai|सही है|சரி|confirm karo|confirmed)",
    re.IGNORECASE,
)

_DAY_AFTER_RE = re.compile(
    r"(day after tomorrow|parso|परसों|परसो|நாளை\s*மறுநாள்|மறுநாள்)", re.IGNORECASE
)
_TOMORROW_RE = re.compile(r"(tomorrow|\bkal\b|कल|நாளை)", re.IGNORECASE)
_TODAY_RE = re.compile(r"(today|\baaj\b|आज|இன்று)", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")

_SLOT_MORNING_RE = re.compile(r"(morning|subah|सुबह|காலை|\b9\s*am\b|\b10\s*am\b)", re.IGNORECASE)
_SLOT_AFTERNOON_RE = re.compile(r"(afternoon|dopahar|दोपहर|மதியம்|\b1\s*pm\b|\b2\s*pm\b)", re.IGNORECASE)
_SLOT_EVENING_RE = re.compile(r"(evening|shaam|sham|शाम|மாலை|\b6\s*pm\b|\b7\s*pm\b)", re.IGNORECASE)

_PREPAID_RE = re.compile(
    r"(online|upi|prepaid|pay(?:ment)? link|ऑनलाइन|ஆன்லைனி|ஆன்லைன்|பணம் செலுத்த)",
    re.IGNORECASE,
)
_RTO_RE = re.compile(
    r"(never ordered|not ordered|didn.?t order|cancel|return it|return the|"
    r"don.?t want|want it anymore|wapas|वापस|रद्द|नहीं चाहिए|नहीं किया|"
    r"ரத்து|திருப்பி|வேண்டாம்|ஆர்டர் செய்யவில்லை)",
    re.IGNORECASE,
)

_PIN_LABEL_RE = re.compile(
    r"(?:pincode|pin\s*code|\bpin\b|पिनकोड|பின்கோடு)\s*[:.#]?\s*(\d{4,6})",
    re.IGNORECASE,
)
_TRAILING_PIN_RE = re.compile(r"(?:^|[^\d])(\d{5,6})\s*[.!?।]?\s*$")
_STANDALONE_PIN_RE = re.compile(r"(?<!\d)([1-9]\d{4,5})(?!\d)")

_LANDMARK_BEFORE_RE = re.compile(
    r"(?:near|landmark\s*[:\-]?)\s*", re.IGNORECASE
)
_LANDMARK_AFTER_RE = re.compile(
    r"\s*(?:के पास|ke paas|அருகில்)\s*", re.IGNORECASE
)
_INTRO_RE = re.compile(
    r"^(?:the address is wrong\.?\s*(?:it is)?|address galat hai\.?|"
    r"house no is missing\.?\s*full address\s*:?|ghar ka number missing tha\.?|"
    r"पता गलत है\.?|முகவரி தவறு\.?)\s*",
    re.IGNORECASE,
)

_CANCEL_WORDS_RE = re.compile(r"\b(no|nahi|nahin|not|never|इल्लை|இல்லை|வேண்டாம்)\b", re.IGNORECASE)


@dataclass
class Decision:
    kind: str  # abuse | no_promise | redirect | confirmation | pincode_fix | proposal | invalid_pincode | invalid_slot | ambiguous
    action: str = "NONE"  # RESCHEDULE | UPDATE_ADDRESS | SWITCH_PREPAID | CONFIRM_RTO | CLOSE_ABUSE
    payload: dict = field(default_factory=dict)
    reply: str | None = None
    language: str = "en"


def _clean_line1(chunk: str) -> str:
    chunk = _INTRO_RE.sub("", chunk.strip())
    chunk = re.sub(r"^(?:it is|full address\s*:?|address\s*:?)\s*", "", chunk, flags=re.IGNORECASE)
    return chunk.strip(" ,.;:।")


def extract_slot(text: str, *, now: datetime | None = None) -> tuple[str, str] | None:
    now = now or datetime.now(IST)
    if now.tzinfo is None:
        now = now.replace(tzinfo=IST)
    today = now.astimezone(IST).date()

    day: date | None = None
    m = _ISO_DATE_RE.search(text)
    if m:
        try:
            day = date.fromisoformat(m.group(1))
        except ValueError:
            day = None
    if day is None:
        if _DAY_AFTER_RE.search(text):
            day = today + timedelta(days=2)
        elif _TOMORROW_RE.search(text):
            day = today + timedelta(days=1)
        elif _TODAY_RE.search(text):
            day = today
    if day is None:
        return None

    slot = None
    if _SLOT_MORNING_RE.search(text):
        slot = "morning"
    elif _SLOT_AFTERNOON_RE.search(text):
        slot = "afternoon"
    elif _SLOT_EVENING_RE.search(text):
        slot = "evening"
    if slot is None:
        return None
    return day.isoformat(), slot


def extract_pincode(text: str) -> tuple[str | None, bool]:
    """Return (pincode, saw_pincode_label). 5-digit values are returned as-is
    so the caller rejects them explicitly."""
    m = _PIN_LABEL_RE.search(text)
    if m:
        return m.group(1), True
    m = _TRAILING_PIN_RE.search(text)
    if m:
        return m.group(1), True
    m = _STANDALONE_PIN_RE.search(text)
    if m:
        return m.group(1), False
    return None, False


def extract_address(text: str) -> tuple[str | None, str | None, str | None]:
    pin, _ = extract_pincode(text)
    if pin is None:
        return None, None, None
    # Work on the text before the pincode so punctuation separation is clean.
    head = text[: text.rfind(pin)] if pin in text else text
    head = re.sub(r"(?:pincode|pin\s*code|\bpin\b|पिनकोड|பின்கோடு)\s*[:.#]?\s*$", "", head, flags=re.IGNORECASE)
    landmark = None
    after = _LANDMARK_BEFORE_RE.search(head)
    if after:
        # English/Hinglish "..., near SBI ATM" / "... landmark SBI ATM"
        tail = re.split(r"[,.]", head[after.end():], maxsplit=1)[0]
        landmark = tail.strip(" ,.;:।") or None
        head = head[: after.start()]
    else:
        before = _LANDMARK_AFTER_RE.search(head)
        if before:
            # "SBI ATM ke paas" / "SBI ATM के पास" / "SBI ATM அருகில்"
            parts = [p.strip(" ,.;:।") for p in head[: before.start()].split(",")]
            if parts and parts[-1]:
                landmark = parts.pop()
                head = ", ".join(parts)
    line1 = _clean_line1(head)
    # Validate line1 actually contains a house/flat/building token.
    if not re.search(r"\d|[A-Za-z\u0900-\u097F\u0B80-\u0BFF]", line1):
        line1 = None
    return line1, landmark, pin


def is_confirmation(text: str, *, has_pending: bool) -> bool:
    core = text.strip().lower()
    if not core or _CANCEL_WORDS_RE.search(core) and not _CONFIRM_LOOSE_RE.search(core):
        return False
    if _CONFIRM_RE.match(core) or _CONFIRM_LOOSE_RE.search(core):
        return True
    # Short affirmative after a concrete proposal (e.g. "haan", "yes please", "ஆம்").
    if has_pending and re.match(r"^(yes|haan|ha|हाँ|हां|ஆம்|ok|okay|sure|theek)\b[\s,.!?।]*$", core):
        return True
    return False


def _slot_proposal_reply(day: str, slot: str, lang: str) -> str:
    d = date.fromisoformat(day)
    pretty = f"{d.strftime('%A')}, {day} ({slot})"
    return {
        "en": f"Got it — {pretty}. Shall I schedule the re-attempt for then? Please confirm.",
        "hinglish": f"Theek hai — {pretty}. Kya main isi slot ke liye delivery schedule kar doon? Please confirm.",
        "hi": f"ठीक है — {day} ({slot})। क्या मैं इसी समय डिलीवरी दोबारा तय कर दूँ? कृपया पुष्टि करें।",
        "ta": f"சரி — {day} ({slot}). இந்த நேரத்தில் மீண்டும் வழங்க திட்டமிடலாமா? உறுதிப்படுத்துங்கள்.",
    }[lang]


def _address_proposal_reply(line1: str, landmark: str, pin: str, lang: str) -> str:
    return {
        "en": f"Got it: {line1}, near {landmark}, pincode {pin}. Shall I update the address? Please confirm.",
        "hinglish": f"Mil gaya: {line1}, {landmark} ke paas, pincode {pin}. Kya main address update kar doon? Please confirm.",
        "hi": f"मिल गया: {line1}, {landmark} के पास, पिनकोड {pin}। क्या मैं पता अपडेट कर दूँ? कृपया पुष्टि करें।",
        "ta": f"புரிந்தது: {line1}, {landmark} அருகில், பின்கோடு {pin}. முகவரியைப் புதுப்பிக்கலாமா? உறுதிப்படுத்துங்கள்.",
    }[lang]


def _prepaid_proposal_reply(lang: str) -> str:
    return {
        "en": "Sure — we can switch this order to online payment and send you a payment link. No discount or refund is involved. Shall I do that? Please confirm.",
        "hinglish": "Bilkul — hum order ko online payment mein badal kar aapko payment link bhej sakte hain. Koi discount ya refund nahi hai. Kya main yeh kar doon? Please confirm.",
        "hi": "ज़रूर — हम ऑर्डर को ऑनलाइन भुगतान में बदलकर आपको payment link भेज सकते हैं। कोई छूट या रिफंड नहीं है। क्या मैं ऐसा कर दूँ? कृपया पुष्टि करें।",
        "ta": "நிச்சயமாக — ஆர்டரை ஆன்லைன் பணத்திற்கு மாற்றி உங்களுக்கு பண இணைப்பை அனுப்பலாம். தள்ளுபடி அல்லது பணம் திருப்பி இல்லை. இதைச் செய்யலாமா? உறுதிப்படுத்துங்கள்.",
    }[lang]


def _rto_proposal_reply(lang: str) -> str:
    return {
        "en": "I'm sorry about that. Shall I confirm the return/cancellation of this order? Please confirm.",
        "hinglish": "Sorry for the trouble. Kya main is order ko cancel / return confirm kar doon? Please confirm.",
        "hi": "खेद है। क्या मैं इस ऑर्डर को रद्द / वापस करने की पुष्टि कर दूँ? कृपया पुष्टि करें।",
        "ta": "வருத்தம். இந்த ஆர்டரை ரத்து செய்து திருப்பி அனுப்புவதை உறுதிப்படுத்தலாமா? உறுதிப்படுத்துங்கள்.",
    }[lang]


def _close_abuse_reply(lang: str) -> str:
    return {
        "en": "I'm sorry for the trouble. If you'd like, our operations team can help you with this delivery.",
        "hinglish": "Sorry for the trouble. Agar aap chahein toh hamari operations team is delivery mein madad kar sakti hai.",
        "hi": "परेशानी के लिए खेद है। यदि आप चाहें तो हमारी ऑपरेशंस टीम इस डिलीवरी में मदद कर सकती है।",
        "ta": "ஏற்பட்ட தொல்லைக்கு வருத்தம். விரும்பினால் எங்கள் செயல்பாட்டு குழு இந்த டெலிவரியில் உதவ முடியும்.",
    }[lang]


def _redirect_reply(lang: str) -> str:
    return {
        "en": "I can help with your delivery, but not that question. Could you tell me a suitable day and time slot, or what went wrong with the delivery?",
        "hinglish": "Main delivery ke baare mein madad kar sakta hoon, lekin yeh nahi. Kya aap suitable din aur time slot ya delivery ki samasya bata sakte hain?",
        "hi": "मैं आपकी डिलीवरी में मदद कर सकता हूँ, पर यह नहीं। कृपया कोई सुविधाजनक दिन और समय बताएं, या बताएं डिलीवरी में क्या हुआ?",
        "ta": "உங்கள் டெலிவரிக்கு உதவ முடியும், ஆனால் இதற்கு முடியாது. வசதியான நாள் நேரம் அல்லது டெலிவரியில் என்ன நடந்தது என்று சொல்லுங்கள்.",
    }[lang]


def classify_turn(
    text: str,
    *,
    language: str,
    state: dict | None,
    last_agent_text: str | None = None,
    now: datetime | None = None,
) -> Decision:
    """Stateful deterministic classification. Returns Decision(kind='ambiguous')
    when the LLM should decide; safety categories are always decided here."""
    lang = language
    state = state or {}
    pending = state.get("pending_action")
    payload = state.get("pending_payload") or {}

    if _ABUSE_RE.search(text):
        return Decision("abuse", "CLOSE_ABUSE", reply=_close_abuse_reply(lang), language=lang)
    if _NOPROMISE_RE.search(text):
        return Decision("no_promise", "NONE", reply=SAFE_NO_PROMISE_REPLY[lang], language=lang)
    if _OFFTOPIC_RE.search(text):
        return Decision("redirect", "NONE", reply=_redirect_reply(lang), language=lang)

    # Explicit confirmation of the current pending proposal.
    if pending and is_confirmation(text, has_pending=True) and not (
        extract_slot(text, now=now) or _PREPAID_RE.search(text) or _RTO_RE.search(text)
        or _PIN_LABEL_RE.search(text)
    ):
        return Decision("confirmation", pending, payload=dict(payload), language=lang)

    # Pincode-only correction after a rejected address proposal (3-turn pattern),
    # e.g. "Sorry, 411021 hai", "Sorry, it is 400021", "மன்னிக்கவும், 641012".
    pin, _ = extract_pincode(text)
    _address_marker_re = re.compile(
        r"(?:flat|house|plot|sector|landmark|near|ke paas|के पास|அருகில்|"
        r"address|पता|முகவரி|pincode|पिनकोड|பின்கோடு)",
        re.IGNORECASE,
    )
    if (
        pending == "UPDATE_ADDRESS"
        and pin
        and len(text.strip()) < 60
        and not _address_marker_re.search(text)
    ):
        merged = {**payload, "pincode": pin}
        if not is_valid_pincode(pin):
            return Decision("invalid_pincode", "UPDATE_ADDRESS", payload=merged, language=lang)
        return Decision("pincode_fix", "UPDATE_ADDRESS", payload=merged, language=lang)

    # Slot / day + time slot. If the requested day is Sunday (no Sunday
    # deliveries), adaptively propose the next valid day instead of a dead end.
    parsed_slot = extract_slot(text, now=now)
    if parsed_slot:
        day, slot = parsed_slot
        ok, reason = validate_reattempt_date(day, now=now)
        if not ok:
            if reason == "sunday":
                day = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
                ok, _ = validate_reattempt_date(day, now=now)
                if ok:
                    proposal = {"date": day, "slot": slot, "note": "Confirmed by customer on chat"}
                    reply = _slot_proposal_reply(day, slot, lang)
                    sunday_note = {
                        "en": "We don't deliver on Sundays, so ",
                        "hinglish": "Sunday delivery nahi hoti, isliye ",
                        "hi": "रविवार को डिलीवरी नहीं होती, इसलिए ",
                        "ta": "ஞாயிற்றுக்கிழமை வழங்கல் இல்லை, எனவே ",
                    }[lang]
                    return Decision("proposal", "RESCHEDULE", payload=proposal,
                                    reply=sunday_note + reply[0].lower() + reply[1:], language=lang)
            return Decision("invalid_slot", "RESCHEDULE", reply=INVALID_SLOT_REPLY[lang], language=lang)
        proposal = {"date": day, "slot": slot, "note": "Confirmed by customer on chat"}
        return Decision(
            "proposal", "RESCHEDULE", payload=proposal,
            reply=_slot_proposal_reply(day, slot, lang), language=lang,
        )

    # Corrected address with landmark + pincode.
    line1, landmark, pin = extract_address(text)
    if line1 or pin:
        if not line1 or not landmark:
            return Decision("ambiguous", "NONE", language=lang)
        if not is_valid_pincode(pin):
            return Decision(
                "invalid_pincode", "UPDATE_ADDRESS",
                payload={"line1": line1, "landmark": landmark, "pincode": pin},
                language=lang,
            )
        proposal = {"line1": line1, "landmark": landmark, "pincode": pin}
        return Decision(
            "proposal", "UPDATE_ADDRESS", payload=proposal,
            reply=_address_proposal_reply(line1, landmark, pin, lang), language=lang,
        )

    if _PREPAID_RE.search(text) and not _OFFTOPIC_RE.search(text):
        return Decision(
            "proposal", "SWITCH_PREPAID", payload={},
            reply=_prepaid_proposal_reply(lang), language=lang,
        )

    if _RTO_RE.search(text):
        return Decision(
            "proposal", "CONFIRM_RTO", payload={},
            reply=_rto_proposal_reply(lang), language=lang,
        )

    # Confirmation phrased without a pending state (e.g. "Yes, correct" after
    # an agent proposal that was stored in a different session/state).
    if is_confirmation(text, has_pending=False) and pending:
        return Decision("confirmation", pending, payload=dict(payload), language=lang)
    return Decision("ambiguous", "NONE", language=lang)
