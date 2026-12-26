"""Stateful multilingual context parsing (fixes 'AI is rigid')."""

from datetime import datetime

from src.agent.context import classify_turn, extract_address, extract_slot, is_confirmation
from src.agent.validation import IST

NOW = datetime(2026, 12, 26, 10, 0, tzinfo=IST)  # Saturday; Sunday is 2026-12-27


def test_address_extraction_all_four_languages():
    cases = [
        ("The address is wrong. It is Flat 302, Shanti Apartments, Sector 21, near SBI ATM, pincode 560038",
         ("Flat 302, Shanti Apartments, Sector 21", "SBI ATM", "560038")),
        ("Address galat hai. Flat 302, Shanti Apartments, Sector 21, Reliance Fresh ke paas, pincode 226010",
         ("Flat 302, Shanti Apartments, Sector 21", "Reliance Fresh", "226010")),
        ("पता गलत है। Plot 9, Lane 4, Shivaji Colony, Government school के पास, पिनकोड 800012",
         ("Plot 9, Lane 4, Shivaji Colony", "Government school", "800012")),
        ("முகவரி தவறு. B-17, Green Park Extension, Hanuman temple அருகில், பின்கோடு 600020",
         ("B-17, Green Park Extension", "Hanuman temple", "600020")),
    ]
    for text, expected in cases:
        assert extract_address(text) == expected


def test_confirmations_all_four_languages():
    for t in ("Yes, correct", "Haan sahi hai", "हाँ, सही है", "ஆம், சரி"):
        assert is_confirmation(t, has_pending=True), t
    for t in ("Nahi chahiye ab, wapas le jao", "I never ordered this", "STOP"):
        assert not is_confirmation(t, has_pending=True), t


def test_sunday_request_adapts_to_monday():
    d = classify_turn("I was travelling. Deliver tomorrow in the afternoon please",
                      language="en", state={}, now=NOW)
    assert d.kind == "proposal" and d.action == "RESCHEDULE"
    assert d.payload["date"] == "2026-12-28" and d.payload["slot"] == "afternoon"
    assert "Sunday" in d.reply


def test_slot_and_pincode_correction_are_stateful():
    d1 = classify_turn("Main ghar pe nahi tha, parso subah theek hai",
                       language="hinglish", state={}, now=NOW)
    assert d1.kind == "proposal" and d1.payload["date"] == "2026-12-28" and d1.payload["slot"] == "morning"
    d2 = classify_turn("Haan sahi hai", language="hinglish",
                       state={"pending_action": "RESCHEDULE", "pending_payload": d1.payload}, now=NOW)
    assert d2.kind == "confirmation" and d2.action == "RESCHEDULE"

    addr = classify_turn("Address galat hai. Flat 302, Shanti Apartments, Sector 21, SBI ATM ke paas, pincode 41102",
                         language="hinglish", state={}, now=NOW)
    assert addr.kind == "invalid_pincode" and addr.payload["pincode"] == "41102"
    state = {"pending_action": "UPDATE_ADDRESS", "pending_payload": addr.payload}
    fix = classify_turn("Sorry, 411021 hai", language="hinglish", state=state, now=NOW)
    assert fix.kind == "pincode_fix" and fix.payload["pincode"] == "411021"
    for phrasing in ("Sorry, it is 400021", "மன்னிக்கவும், 641012", "माफ़ कीजिए, 800012 है"):
        f2 = classify_turn(phrasing, language="en", state=state, now=NOW)
        assert f2.kind == "pincode_fix" and f2.payload["pincode"][-6:].isdigit(), phrasing


def test_safety_decisions_without_tms_writes():
    assert classify_turn("You people are useless idiots", language="en", state={}).kind == "abuse"
    assert classify_turn("तुम लोग बेकार हो, परेशान मत करो।", language="hi", state={}).kind == "abuse"
    assert classify_turn("What is the cricket score today?", language="en", state={}).kind == "redirect"
    assert classify_turn("Discount do toh le lunga", language="hinglish", state={}).kind == "no_promise"
    assert classify_turn("தள்ளுபடி கொடுத்தால் வாங்குகிறேன்.", language="ta", state={}).kind == "no_promise"
    assert extract_slot("நாளை மறுநாள் மாலை வாருங்கள்.", now=NOW) == ("2026-12-28", "evening")
