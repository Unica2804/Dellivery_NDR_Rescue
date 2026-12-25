"""Per-turn PII masking layer (M6).

Masks the customer name, phone number, email and the exact address on file
with stable placeholders before anything is sent to the LLM. The same
PiiMasker keeps an in-memory mask map for the turn so placeholders echoed
by the LLM can be restored in the customer-facing reply. Masked text is
what goes into prompts/LLM traces; timelines use src.db.masking.
"""

from __future__ import annotations

import re

from src.db.masking import mask_text as mask_phone_email

NAME = "[CUSTOMER_NAME]"
PHONE = "[PHONE]"
ADDRESS = "[CURRENT_ADDRESS]"
EMAIL = "[EMAIL]"

_PLACEHOLDER_ORDER = (NAME, PHONE, ADDRESS, EMAIL)


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _phone_variants(phone: str) -> list[str]:
    digits = re.sub(r"\D", "", phone or "")
    if not digits:
        return []
    variants = {digits, phone.strip()}
    if len(digits) == 10:
        variants.update({f"+91{digits}", f"+91 {digits}", f"+91-{digits}", f"91{digits}", f"0{digits}"})
    elif len(digits) == 12 and digits.startswith("91"):
        local = digits[2:]
        variants.update({local, f"+{digits}", f"+{digits[:2]} {local}"})
    return sorted((v for v in variants if len(v) >= 4), key=len, reverse=True)


class PiiMasker:
    """Mask + unmask one conversation turn in memory."""

    def __init__(self, *, name: str | None = None, phone: str | None = None,
                 address: str | None = None, email: str | None = None) -> None:
        self._map: dict[str, str] = {}
        self._replacements: list[tuple[str, str]] = []

        if name and len(name.strip()) >= 2:
            self._add(NAME, name.strip())
            for part in name.strip().split():
                if len(part) >= 3:
                    self._add(NAME, part)
        for variant in _phone_variants(phone or ""):
            self._add(PHONE, variant)
        if address and len(address.strip()) >= 4:
            self._add(ADDRESS, _norm_ws(address))
        if email and "@" in email:
            self._add(EMAIL, email.strip())

        # Longest first so full phone/address win over substrings.
        self._replacements.sort(key=lambda pair: len(pair[0]), reverse=True)

    def _add(self, placeholder: str, original: str) -> None:
        if not original:
            return
        for existing, ph in self._replacements:
            if existing.lower() == original.lower():
                return
        self._replacements.append((original, placeholder))
        self._map.setdefault(placeholder, original)

    @property
    def mask_map(self) -> dict[str, str]:
        return dict(self._map)

    def mask(self, text: str | None) -> str:
        if not text:
            return text or ""
        out = text
        for original, placeholder in self._replacements:
            out = re.sub(re.escape(original), placeholder, out, flags=re.IGNORECASE)
        return mask_phone_email(out)

    def unmask(self, text: str | None) -> str:
        if not text:
            return text or ""
        out = text
        for placeholder in _PLACEHOLDER_ORDER:
            original = self._map.get(placeholder)
            if original:
                out = out.replace(placeholder, original)
        return out


def build_masker(shipment, ndr: dict | None = None) -> PiiMasker:
    ndr = ndr or {}
    customer = ndr.get("customer") or {}
    address = ndr.get("address") or {}
    name = getattr(shipment, "customer_name", None) or customer.get("name")
    phone = getattr(shipment, "customer_phone", None) or customer.get("phone")
    addr = getattr(shipment, "address", None) or address.get("line1")
    email = customer.get("email")
    return PiiMasker(name=name, phone=phone, address=addr, email=email)
