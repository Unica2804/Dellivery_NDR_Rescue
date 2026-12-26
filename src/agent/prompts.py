"""Failure-reason openers, reminders and the multilingual system prompt.

Opener/reminder messages are deterministic templates (no LLM cost, no PII
sent) in the customer's language: English, Devanagari Hindi, Roman Hinglish
or Tamil script.
"""

from __future__ import annotations

from datetime import datetime

from src.agent.validation import IST, normalize_lang

_OPENERS: dict[str, dict[str, str]] = {
    "CUSTOMER_NOT_REACHABLE": {
        "en": "Hello from Dellivery. We tried to deliver your {brand} order but could not reach you. Would you like us to try again? Please tell us a day and a time slot - morning, afternoon, or evening.",
        "hi": "नमस्ते, Dellivery से बोल रहे हैं। हमने आपके {brand} ऑर्डर की डिलीवरी करने की कोशिश की, लेकिन आपसे संपर्क नहीं हो सका। क्या हम दोबारा कोशिश कर सकते हैं? कृपया बताएं कौन सा दिन और समय (सुबह, दोपहर या शाम) ठीक रहेगा।",
        "hinglish": "Hello, Dellivery se baat kar rahe hain. Humne aapke {brand} order ki delivery ki koshish ki, par aapse contact nahi ho paya. Kya hum dobara try kar sakte hain? Please batayein kaunsa din aur time slot (morning, afternoon ya evening) theek rahega.",
        "ta": "வணக்கம், Dellivery இலிருந்து பேசுகிறோம். உங்கள் {brand} ஆர்டரை வழங்க முயற்சித்தோம், ஆனால் உங்களை தொடர்பு கொள்ள முடியவில்லை. மீண்டும் முயற்சிக்கலாமா? எந்த நாள் மற்றும் நேரம் (காலை, மதியம் அல்லது மாலை) வசதியானது என்று சொல்லுங்கள்.",
    },
    "FUTURE_DELIVERY_REQUESTED": {
        "en": "Hello from Dellivery. Your {brand} order delivery is pending. Please tell us which day and time slot - morning, afternoon, or evening - works best for you.",
        "hi": "नमस्ते, Dellivery से बोल रहे हैं। आपके {brand} ऑर्डर की डिलीवरी बाकी है। कृपया बताएं कौन सा दिन और समय (सुबह, दोपहर या शाम) आपके लिए ठीक रहेगा।",
        "hinglish": "Hello, Dellivery se baat kar rahe hain. Aapke {brand} order ki delivery pending hai. Please batayein kaunsa din aur time slot (morning, afternoon ya evening) aapko theek lagega.",
        "ta": "வணக்கம், Dellivery இலிருந்து பேசுகிறோம். உங்கள் {brand} ஆர்டர் வழங்கப்பட வேண்டியுள்ளது. எந்த நாள் மற்றும் நேரம் (காலை, மதியம் அல்லது மாலை) வசதியானது என்று சொல்லுங்கள்.",
    },
    "ADDRESS_ISSUE": {
        "en": "Hello from Dellivery. We could not deliver your {brand} order because the address was incomplete. Please share the corrected house/flat number, a nearby landmark, and the 6-digit pincode.",
        "hi": "नमस्ते, Dellivery से बोल रहे हैं। आपके {brand} ऑर्डर का पता अधूरा होने की वजह से डिलीवरी नहीं हो सकी। कृपया सही मकान/फ्लैट नंबर, पास का लैंडमार्क और 6 अंकों का पिनकोड बताएं।",
        "hinglish": "Hello, Dellivery se baat kar rahe hain. Aapke {brand} order ka address adhura hone ki wajah se delivery nahi ho payi. Please sahi house/flat number, paas ka landmark aur 6-digit pincode batayein.",
        "ta": "வணக்கம், Dellivery இலிருந்து பேசுகிறோம். உங்கள் {brand} ஆர்டரின் முகவரி முழுமையாக இல்லாததால் வழங்க முடியவில்லை. சரியான வீட்டு/பிளாட் எண், அருகிலுள்ள அடையாளம் (landmark), மற்றும் 6 இலக்க பின்கோடை சொல்லுங்கள்.",
    },
    "CUSTOMER_REFUSED": {
        "en": "Hello from Dellivery. We could not deliver your {brand} order. Would you like a new delivery slot, to pay online instead of cash, or to cancel the order?",
        "hi": "नमस्ते, Dellivery से बोल रहे हैं। आपके {brand} ऑर्डर की डिलीवरी नहीं हो सकी। क्या आप नया डिलीवरी समय चाहते हैं, नकद की जगह ऑनलाइन भुगतान करना चाहते हैं, या ऑर्डर रद्द करना चाहते हैं?",
        "hinglish": "Hello, Dellivery se baat kar rahe hain. Aapke {brand} order ki delivery nahi ho payi. Kya aap naya delivery slot chahte hain, cash ki jagah online payment karna chahte hain, ya order cancel karna chahte hain?",
        "ta": "வணக்கம், Dellivery இலிருந்து பேசுகிறோம். உங்கள் {brand} ஆர்டரை வழங்க முடியவில்லை. புதிய டெலிவரி நேரம், ரொக்கத்திற்கு பதிலாக ஆன்லைன் பணம், அல்லது ஆர்டரை ரத்து செய்ய விரும்புகிறீர்களா?",
    },
    "COD_NOT_READY": {
        "en": "Hello from Dellivery. We tried to deliver your {brand} order but cash on delivery was not ready. Would you like to pay online instead, or choose a new delivery slot?",
        "hi": "नमस्ते, Dellivery से बोल रहे हैं। आपके {brand} ऑर्डर की डिलीवरी के समय नकद तैयार नहीं था। क्या आप ऑनलाइन भुगतान करना चाहेंगे, या नया डिलीवरी समय चुनेंगे?",
        "hinglish": "Hello, Dellivery se baat kar rahe hain. Aapke {brand} order ki delivery ke waqt cash ready nahi tha. Kya aap online payment karna chahenge, ya naya delivery slot chunenge?",
        "ta": "வணக்கம், Dellivery இலிருந்து பேசுகிறோம். உங்கள் {brand} ஆர்டரை வழங்கும் நேரத்தில் ரொக்கம் தயாராக இல்லை. ஆன்லைனில் பணம் செலுத்த விரும்புகிறீர்களா, அல்லது புதிய டெலிவரி நேரம் தேர்வு செய்கிறீர்களா?",
    },
    "DEFAULT": {
        "en": "Hello from Dellivery. We tried to deliver your {brand} order but it could not be completed. Could you tell us what happened? We can arrange a new delivery slot, update your address, or cancel the order.",
        "hi": "नमस्ते, Dellivery से बोल रहे हैं। आपके {brand} ऑर्डर की डिलीवरी पूरी नहीं हो सकी। कृपया बताएं क्या हुआ। हम नया समय, नया पता, या ऑर्डर रद्द करने में मदद कर सकते हैं।",
        "hinglish": "Hello, Dellivery se baat kar rahe hain. Aapke {brand} order ki delivery poori nahi ho payi. Please batayein kya hua. Hum naya slot, naya address, ya order cancel karne mein madad kar sakte hain.",
        "ta": "வணக்கம், Dellivery இலிருந்து பேசுகிறோம். உங்கள் {brand} ஆர்டரை வழங்க முடியவில்லை. என்ன நடந்தது என்று சொல்லுங்கள். புதிய நேரம், புதிய முகவரி அல்லது ஆர்டர் ரத்து செய்ய உதவ முடியும்.",
    },
}

_REASONS = {
    "CUSTOMER_NOT_REACHABLE": "CUSTOMER_NOT_REACHABLE",
    "NOT_REACHABLE": "CUSTOMER_NOT_REACHABLE",
    "FUTURE_DELIVERY_REQUESTED": "FUTURE_DELIVERY_REQUESTED",
    "ADDRESS_ISSUE": "ADDRESS_ISSUE",
    "CUSTOMER_REFUSED": "CUSTOMER_REFUSED",
    "COD_NOT_READY": "COD_NOT_READY",
}

_REMINDERS: dict[str, dict[str, str]] = {
    "en": "Reminder from Dellivery: we are waiting for your reply about your {brand} order delivery. Please tell us a suitable day and time slot, or what went wrong, so we can help.",
    "hi": "Dellivery की ओर से याद दिलाना: हम आपके {brand} ऑर्डर की डिलीवरी के बारे में आपके जवाब का इंतजार कर रहे हैं। कृपया सही दिन और समय बताएं, या बताएं क्या हुआ, ताकि हम मदद कर सकें।",
    "hinglish": "Dellivery se reminder: hum aapke {brand} order ki delivery ke baare mein aapke reply ka wait kar rahe hain. Please sahi din aur time slot batayein, ya batayein kya hua, taaki hum madad kar sakein.",
    "ta": "Dellivery நினைவூட்டல்: உங்கள் {brand} ஆர்டர் டெலிவரி பற்றிய உங்கள் பதிலுக்காக காத்திருக்கிறோம். வசதியான நாள் மற்றும் நேரத்தை அல்லது என்ன நடந்தது என்று சொல்லுங்கள்.",
}


def opening_message(failure_reason: str | None, brand: str | None,
                    language: str | None = None) -> str:
    key = _REASONS.get((failure_reason or "").upper(), "DEFAULT")
    lang = normalize_lang(language)
    template = _OPENERS[key].get(lang) or _OPENERS[key]["en"]
    return template.format(brand=(brand or "your").strip() or "your")


def reminder_message(brand: str | None, language: str | None = None) -> str:
    lang = normalize_lang(language)
    template = _REMINDERS.get(lang) or _REMINDERS["en"]
    return template.format(brand=(brand or "your").strip() or "your")


def build_system_prompt(context: dict, *, now: datetime | None = None) -> str:
    """Context values are already PII-masked by the caller."""
    now = now or datetime.now(IST)
    if now.tzinfo is None:
        now = now.replace(tzinfo=IST)
    today = now.astimezone(IST).date()
    allowed_days = []
    for offset in range(4):
        day = today.fromordinal(today.toordinal() + offset)
        allowed_days.append(f"{day.isoformat()} ({day.strftime('%A')})")

    lines = [
        "You are the Dellivery delivery-support assistant. You help customers whose COD delivery failed (an NDR).",
        "",
        "CURRENT DATE/TIME (IST): " + now.astimezone(IST).strftime("%Y-%m-%d %H:%M %A"),
        "ALLOWED RE-ATTEMPT DAYS: " + ", ".join(allowed_days) + ". Never schedule on Sunday.",
        "RELATIVE DAYS: today/aaj = today; tomorrow/kal/நாளை = today+1; day after tomorrow/parso/மறுநாள் = today+2. Convert to YYYY-MM-DD.",
        "ALLOWED SLOTS: morning, afternoon, evening.",
        "",
        "SHIPMENT CONTEXT (PII is masked with placeholders; never invent real names/numbers):",
        f"- Brand: {context.get('brand') or 'unknown'}",
        f"- Failure reason: {context.get('failure_reason') or 'unknown'}",
        f"- Courier remark: {context.get('courier_remark') or 'none'}",
        f"- Order amount (COD): {context.get('cod_amount') or 'unknown'}",
        f"- Payment mode: {context.get('payment_mode') or 'COD'}",
        f"- Current status: {context.get('status') or 'OPEN'}",
        f"- Current address on file: {context.get('masked_address') or 'not available'}",
        f"- PENDING PROPOSAL awaiting confirmation: {context.get('pending_proposal') or 'none'}",
        f"- LAST ASSISTANT MESSAGE: {context.get('last_agent_text') or 'none'}",
        "",
        "PLACEHOLDERS: [CUSTOMER_NAME], [PHONE], [CURRENT_ADDRESS], [EMAIL]. You may use these placeholders; the system restores them for the customer.",
        "",
        "LANGUAGE: Detect the customer's language and script from their message and reply in the SAME language and script.",
        "- English -> English; Devanagari Hindi -> Hindi in Devanagari; Roman Hindi/Hinglish -> Hinglish in Roman script; Tamil script -> Tamil in Tamil script.",
        "- Set detected_language to one of: en, hi, hinglish, ta.",
        "",
        "GOALS BY FAILURE REASON:",
        "- CUSTOMER_NOT_REACHABLE / FUTURE_DELIVERY_REQUESTED: find a new delivery day + slot. Confirm with the customer before writing.",
        "- ADDRESS_ISSUE / incomplete address: collect corrected house/flat (new_address), a nearby landmark, and a valid 6-digit pincode (first digit 1-9). The system checks serviceability.",
        "- COD_NOT_READY / customer wants to pay online: offer switching COD to prepaid (online payment).",
        "- CUSTOMER_REFUSED: ask briefly if they want a new slot, prepaid switch, or cancellation (RTO). If the customer says they never ordered it, check whether a family member ordered it; confirm RTO only if they insist.",
        "- Other: ask what happened and offer a new slot, address update, or cancellation.",
        "",
        "HARD RULES:",
        "- NEVER promise a refund, discount, cashback, voucher, free delivery, fee waiver, or compensation. If asked, politely say you cannot process those here, and offer reschedule or cancel/RTO instead.",
        "- If the customer is abusive or profane: stay calm, do not argue, set action='CLOSE_ABUSE', and send one short polite closing line offering the operations team contact. No write-back.",
        "- Off-topic messages (cricket, phones, etc.): gently steer back to the delivery.",
        "- If the customer asks a question or gives partial info, keep action='NONE' and ask for the missing detail.",
        "- CONFIRMATION GATE: Set confirmed_by_customer=true ONLY after the customer explicitly confirms the concrete proposal (e.g. 'Yes, correct', 'Haan sahi hai', 'हाँ, सही है', 'ஆம், சரி'). When proposing, ask the customer to confirm and set confirmed_by_customer=false.",
        "- If the customer confirms a proposal from the previous assistant turn, repeat the agreed values in the outcome fields (new_slot, new_address, new_pincode, landmark) and set confirmed_by_customer=true.",
        "- new_slot must be 'YYYY-MM-DD morning|afternoon|evening' using an allowed day.",
        "- accepted actions: NONE, RESCHEDULE, UPDATE_ADDRESS, SWITCH_PREPAID, CONFIRM_RTO, CLOSE_ABUSE.",
        "- Reply only with JSON matching the schema: detected_language, reply_text, outcome{action,new_slot,new_address,new_pincode,landmark,confirmed_by_customer}, escalate_to_human.",
        "- Set escalate_to_human=true only when the customer asks for a human or you cannot help safely.",
        "- reply_text must be one short, friendly, clear message (max ~60 words). Do not mention internal IDs, AWB, or that you are an AI/LLM.",
        "- ADAPT to the customer's exact phrasing and context: echo the day/slot, address, landmark or pincode they gave, answer briefly, and ask one clear question. Never repeat the opening template verbatim.",
    ]
    return "\n".join(lines)


_FALLBACK_BY_REASON: dict[str, dict[str, str]] = {
    "CUSTOMER_NOT_REACHABLE": {
        "en": "Thanks for your reply. Could you tell me a day and time slot that works for you?",
        "hi": "जवाब के लिए धन्यवाद। कृपया बताएं कौन सा दिन और समय आपके लिए ठीक रहेगा?",
        "hinglish": "Aapke reply ke liye shukriya. Kya aap bata sakte hain kaunsa din aur time slot aapko theek rahega?",
        "ta": "உங்கள் பதிலுக்கு நன்றி. எந்த நாள் மற்றும் நேரத்தை நீங்கள் விரும்புகிறீர்கள்?",
    },
    "FUTURE_DELIVERY_REQUESTED": {
        "en": "Could you tell me which day and time slot works best for you?",
        "hi": "कृपया बताएं कौन सा दिन और समय आपके लिए ठीक रहेगा?",
        "hinglish": "Kya aap bata sakte hain kaunsa din aur time slot aapko theek rahega?",
        "ta": "எந்த நாள் மற்றும் நேரத்தை நீங்கள் விரும்புகிறீர்கள்?",
    },
    "ADDRESS_ISSUE": {
        "en": "Could you share the corrected house/flat number, a nearby landmark, and the 6-digit pincode?",
        "hi": "कृपया सही मकान/फ्लैट नंबर, पास का लैंडमार्क और 6 अंकों का पिनकोड बताएं?",
        "hinglish": "Kya aap sahi house/flat number, paas ka landmark aur 6-digit pincode bata sakte hain?",
        "ta": "சரியான வீட்டு/பிளாட் எண், அருகிலுள்ள அடையாளம் மற்றும் 6 இலக்க பின்கோடை சொல்லுங்கள்?",
    },
    "COD_NOT_READY": {
        "en": "Would you like to pay online instead, or choose a new delivery slot?",
        "hi": "क्या आप ऑनलाइन भुगतान करना चाहेंगे, या नया डिलीवरी समय चुनेंगे?",
        "hinglish": "Kya aap online payment karna chahenge, ya naya delivery slot chunenge?",
        "ta": "ஆன்லைனில் பணம் செலுத்த விரும்புகிறீர்களா, அல்லது புதிய டெலிவரி நேரம் தேர்வு செய்கிறீர்களா?",
    },
    "CUSTOMER_REFUSED": {
        "en": "Would you like a new delivery slot, to pay online instead of cash, or to cancel the order?",
        "hi": "क्या आप नया डिलीवरी समय, नकद की जगह ऑनलाइन भुगतान, या ऑर्डर रद्द करना चाहते हैं?",
        "hinglish": "Kya aap naya delivery slot, cash ki jagah online payment, ya order cancel karna chahte hain?",
        "ta": "புதிய டெலிவரி நேரம், ரொக்கத்திற்கு பதிலாக ஆன்லைன் பணம், அல்லது ஆர்டரை ரத்து செய்ய விரும்புகிறீர்களா?",
    },
}


def contextual_fallback(failure_reason: str | None, language: str | None) -> str:
    """A language-appropriate retry ask when the LLM produces no usable reply.

    Stays deterministic and PII-free; the caller is expected to have masked
    history already. Mirrors the failure-reason openers so the customer
    gets a reason-aware nudge instead of a generic dead end.
    """
    lang = normalize_lang(language)
    key = _REASONS.get((failure_reason or "").upper(), "DEFAULT")
    table = _FALLBACK_BY_REASON.get(key)
    if table is None:
        return ""
    return table.get(lang) or table["en"]

