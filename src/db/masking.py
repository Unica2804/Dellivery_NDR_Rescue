"""PII masking for logs, timeline metadata and LLM prompts (M6 foundation)."""

from __future__ import annotations

import copy
import re

MASK = "***"

_SENSITIVE_KEYS = {
    "name",
    "customer_name",
    "customer",
    "phone",
    "customer_phone",
    "mobile",
    "email",
    "line1",
    "address",
    "street",
    "tms_api_key",
    "api_key",
    "token",
    "secret",
    "password",
}

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
# Indian mobile: optional +91 prefix, 10 digits starting 6-9. Pincodes (6 digits) are untouched.
_PHONE_RE = re.compile(r"(?:\+91[\s-]?|91(?=\d{10})|0)?[6-9]\d{9}")


def mask_text(text: str) -> str:
    """Mask emails and phone numbers inside free text."""
    if not text:
        return text
    text = _EMAIL_RE.sub(MASK, text)
    return _PHONE_RE.sub(MASK, text)


def mask_metadata(obj):
    """Deep-copy obj, masking values under sensitive keys and any phone/email in strings."""
    obj = copy.deepcopy(obj)
    if isinstance(obj, dict):
        return {
            k: (MASK if k.lower() in _SENSITIVE_KEYS else mask_metadata(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [mask_metadata(v) for v in obj]
    if isinstance(obj, str):
        return mask_text(obj)
    return obj
