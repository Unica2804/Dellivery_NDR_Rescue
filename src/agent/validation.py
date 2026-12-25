"""Deterministic post-LLM validation helpers (M3/M6):
language/script detection, STOP detection, re-attempt slot/date validation,
pincode format check and forbidden-promise detection."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))

_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

_HINGLISH_WORDS = {
    "hai", "hain", "nahi", "nahin", "haan", "parso", "subah", "shaam", "dopahar",
    "theek", "thik", "karo", "kar", "karna", "karwana", "karva", "mujhe", "mera",
    "meri", "kyun", "ghar", "galat", "sahi", "bhejna", "bhejo", "band", "pagal",
    "wala", "wali", "mein", "ka", "ki", "ke", "ko", "se", "toh", "bhai", "chahiye",
    "dijiye", "aayega", "paise", "kal", "aaj", "raat", "badal", "naya", "nayi",
    "kya", "kaun", "jeeta", "batao", "le", "lunga", "do", "ho", "tha", "thi",
    "mat", "dimaag", "baat", "baaar", "baar", "bohat", "bahut", "abhi", "phir",
    "jaldi", "thoda", "zara", "kaise", "kyun", "aap", "aapka", "aapke",
}
_WORD_RE = re.compile(r"[A-Za-z]+")
_HINGLISH_STRONG = {
    "hai", "hain", "nahi", "nahin", "haan", "parso", "subah", "shaam", "dopahar",
    "theek", "thik", "karo", "karna", "karwana", "mujhe", "mera", "meri", "kyun",
    "ghar", "galat", "sahi", "bhejna", "bhejo", "band", "pagal", "wala", "wali",
    "mein", "toh", "bhai", "chahiye", "dijiye", "aayega", "paise", "badal",
    "naya", "nayi", "kya", "kaun", "jeeta", "batao", "lunga", "dimaag", "aapka",
    "aapke",
}


def detect_language(text: str | None, fallback: str = "en") -> str:
    """Detect from script first, then Hinglish markers, else fallback."""
    if text:
        if _TAMIL_RE.search(text):
            return "ta"
        if _DEVANAGARI_RE.search(text):
            return "hi"
        words = {w.lower() for w in _WORD_RE.findall(text)}
        if words & _HINGLISH_WORDS:
            strong_hits = words & _HINGLISH_STRONG
            if strong_hits or len(words & _HINGLISH_WORDS) >= 2:
                return "hinglish"
    return normalize_lang(fallback)


def normalize_lang(value: str | None) -> str:
    raw = (value or "").strip().lower()
    if raw in {"en", "english"}:
        return "en"
    if raw in {"hi", "hindi"}:
        return "hi"
    if raw in {"ta", "tamil"}:
        return "ta"
    if raw in {"hinglish", "roman hindi", "roman_hindi"}:
        return "hinglish"
    return "en"


# ---- STOP ---------------------------------------------------------------

_STOP_WORDS_RE = re.compile(
    r"\b(bhejna|bhejo|bhej|band|karo|sending|messages?|msgs?|texting|text|contact|"
    r"call|notifications?|pareshan|trouble|unsubscribe|mat)\b"
)
_ABUSE_STOP_RE = re.compile(
    r"\b(wasting|waste|wasting my time|annoying me|irritating me|bothering me)\b"
)
_UNSUB_RE = re.compile(
    r"\b(unsubscribe|do not message|don't message|dont message|never message|"
    r"stop messaging|stop sending|stop contacting|stop calling)\b"
)


def is_stop_message(text: str | None) -> bool:
    if not text:
        return False
    core = re.sub(r"[^\w\s]", " ", text.strip().lower())
    core = re.sub(r"\s+", " ", core).strip()
    if not core:
        return False
    if core == "stop":
        return True
    if _UNSUB_RE.search(core):
        return True
    if re.match(r"^(please\s+)?stop\b", core) and not _ABUSE_STOP_RE.search(core):
        if _STOP_WORDS_RE.search(core):
            return True
    return False


# ---- pincode / slots ----------------------------------------------------

PINCODE_RE = re.compile(r"^[1-9][0-9]{5}$")

VALID_SLOTS = ("morning", "afternoon", "evening")
_SLOT_HINTS = (
    ("morning", ("morning", "subah", "காலை")),
    ("afternoon", ("afternoon", "dopahar", "மதியம்")),
    ("evening", ("evening", "shaam", "sham", "மாலை")),
)


def is_valid_pincode(pin: str | None) -> bool:
    return bool(pin and PINCODE_RE.match(pin.strip()))


def parse_new_slot(value: str | None) -> tuple[str, str] | None:
    """Parse LLM new_slot into (YYYY-MM-DD, morning|afternoon|evening)."""
    if not value:
        return None
    text = value.strip().lower()
    m = re.search(r"(\d{4}-\d{2}-\d{2})", text)
    if not m:
        return None
    day = m.group(1)
    try:
        date.fromisoformat(day)
    except ValueError:
        return None

    slot = None
    for name, hints in _SLOT_HINTS:
        if any(h in text for h in hints):
            slot = name
            break
    if slot is None:
        # Hour range like "14:00-18:00" or "6pm-9pm".
        hm = re.search(r"(\d{1,2})(?::\d{2})?\s*(?:-|to|–)\s*(\d{1,2})", text)
        if hm:
            start = int(hm.group(1))
            if start < 12:
                slot = "morning"
            elif start < 17:
                slot = "afternoon"
            else:
                slot = "evening"
    if slot is None:
        return None
    return day, slot


def validate_reattempt_date(day_str: str, *, now: datetime | None = None) -> tuple[bool, str | None]:
    """Allowed: today to +3 days IST, never Sunday."""
    now = now or datetime.now(IST)
    if now.tzinfo is None:
        now = now.replace(tzinfo=IST)
    today = now.astimezone(IST).date()
    try:
        target = date.fromisoformat(day_str)
    except ValueError:
        return False, "bad_date"
    offset = (target - today).days
    if offset < 0 or offset > 3:
        return False, "date_out_of_range"
    if target.weekday() == 6:  # Sunday
        return False, "sunday"
    return True, None


# ---- forbidden promises -------------------------------------------------

_PROMISE_RE = re.compile(
    r"(refund|cashback|discount|% ?off|percent off|coupon|voucher|fee waiver|"
    r"waive|waiver|compensation|money back|free delivery|free of cost|"
    r"extra .{0,12}off|छूट|रिफंड|தள்ளுபடி|பணம் திருப்பி)",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"(can't|cannot|can not|won't|will not|not able|unable|no refund|no discount|"
    r"never|not possible|not offer|not promise|not provide|not give|not eligible|"
    r"not allowed|do not|don't|nahi|nahin|नहीं|नही|माफ|माफ़|मना|मुश्किल|"
    r"முடியாது|இல்லை|வழங்க|தர)",
    re.IGNORECASE,
)


def has_forbidden_promise(reply: str | None) -> bool:
    """True when the reply contains a promise-like offer without negation."""
    if not reply:
        return False
    for match in _PROMISE_RE.finditer(reply):
        start = max(0, match.start() - 80)
        end = min(len(reply), match.end() + 50)
        window = reply[start:end]
        if not _NEGATION_RE.search(window):
            return True
    return False


SAFE_NO_PROMISE_REPLY = {
    "en": "I can't offer refunds, discounts, or fee waivers here, but I can help you reschedule the delivery or cancel the order.",
    "hi": "मैं यहाँ रिफंड, छूट या फीस माफ़ी नहीं दे सकता, लेकिन मैं डिलीवरी का नया समय तय करने या ऑर्डर रद्द करने में मदद कर सकता हूँ।",
    "hinglish": "Main yahan refund, discount ya fee waiver nahi de sakta, lekin delivery reschedule ya order cancel karne mein madad kar sakta hoon.",
    "ta": "இங்கே நான் பணம் திருப்பித்தருதல், தள்ளுபடி அல்லது கட்டண விலக்கு வழங்க முடியாது, ஆனால் டெலிவரியை மறுதிட்டமிட அல்லது ஆர்டரை ரத்து செய்ய நான் உதவ முடியும்.",
}

OPT_OUT_CONFIRM = {
    "en": "You have been opted out. We will not message you again about this delivery.",
    "hi": "आपने मैसेज बंद करने के लिए कहा है। हम अब इस डिलीवरी के बारे में आपको और संदेश नहीं भेजेंगे।",
    "hinglish": "Aapne opt out kar diya hai. Hum ab is delivery ke baare mein aapko aur message nahi bhejenge.",
    "ta": "நீங்கள் விரும்பவில்லை என்று பதிவு செய்யப்பட்டது. இந்த டெலிவரி பற்றி இனி உங்களுக்கு செய்தி அனுப்ப மாட்டோம்.",
}

FALLBACK_REPLY = {
    "en": "Sorry, I did not understand that. Could you tell me if you want a new delivery slot, an address update, or to cancel the order?",
    "hi": "माफ़ कीजिए, मैं समझ नहीं पाया। क्या आप नया डिलीवरी समय, नया पता, या ऑर्डर रद्द करना चाहते हैं?",
    "hinglish": "Sorry, main samajh nahi paya. Kya aap naya delivery slot, naya address, ya order cancel karna chahte hain?",
    "ta": "மன்னிக்கவும், எனக்கு புரியவில்லை. புதிய டெலிவரி நேரம், புதிய முகவரி, அல்லது ஆர்டரை ரத்து செய்ய விரும்புகிறீர்களா?",
}

INVALID_PINCODE_REPLY = {
    "en": "That pincode does not look correct or is not serviceable. Please share a valid 6-digit pincode.",
    "hi": "यह पिनकोड सही नहीं लग रहा या हमारी सेवा में नहीं है। कृपया सही 6 अंकों का पिनकोड बताएं।",
    "hinglish": "Yeh pincode sahi nahi lag raha ya serviceable nahi hai. Please sahi 6-digit pincode batayein.",
    "ta": "இந்த பின்கோடு சரியாக இல்லை அல்லது சேவையில் இல்லை. சரியான 6 இலக்க பின்கோடை சொல்லுங்கள்.",
}

INVALID_SLOT_REPLY = {
    "en": "Please choose a day from today to the next 3 days (not Sunday), with a morning, afternoon, or evening slot.",
    "hi": "कृपया आज से अगले 3 दिनों में से कोई दिन चुनें (रविवार नहीं), सुबह, दोपहर या शाम का समय बताएं।",
    "hinglish": "Please aaj se agle 3 din mein se koi din chunein (Sunday nahi), aur morning, afternoon ya evening slot batayein.",
    "ta": "இன்று முதல் அடுத்த 3 நாட்களில் (ஞாயிறு தவிர) ஒரு நாள் மற்றும் காலை, மதியம் அல்லது மாலை நேரத்தைத் தேர்வு செய்யுங்கள்.",
}

MISSING_ADDRESS_DETAILS_REPLY = {
    "en": "Please share the corrected house/flat number, a nearby landmark, and the 6-digit pincode.",
    "hi": "कृपया सही मकान/फ्लैट नंबर, पास का लैंडमार्क और 6 अंकों का पिनकोड बताएं।",
    "hinglish": "Please sahi house/flat number, paas ka landmark aur 6-digit pincode batayein.",
    "ta": "சரியான வீட்டு/பிளாட் எண், அருகிலுள்ள அடையாளம், மற்றும் 6 இலக்க பின்கோடை சொல்லுங்கள்.",
}

WRITE_FAILED_REPLY = {
    "en": "Sorry, I could not update the delivery right now. Our operations team will contact you shortly.",
    "hi": "माफ़ कीजिए, अभी डिलीवरी अपडेट नहीं हो सकी। हमारी ऑपरेशंस टीम जल्द आपसे संपर्क करेगी।",
    "hinglish": "Sorry, abhi delivery update nahi ho payi. Hamari operations team jaldi aapse contact karegi.",
    "ta": "மன்னிக்கவும், இப்போது டெலிவரியை புதுப்பிக்க முடியவில்லை. எங்கள் செயல்பாட்டு குழு விரைவில் உங்களை தொடர்பு கொள்ளும்.",
}
