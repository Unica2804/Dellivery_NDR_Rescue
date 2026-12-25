"""OpenRouter LLM client (M3) with structured JSON output.

Default model: nvidia/nemotron-3.5-lightning:free (override with
OPENROUTER_MODEL). Key comes from OPENROUTER_API_KEY. Prompts are already
PII-masked by the caller; this module never logs prompt content.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re

import httpx

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning:free"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class LLMError(Exception):
    """LLM call failed or returned unusable JSON."""


def _extract_json(content: str) -> dict:
    text = (content or "").strip()
    text = _FENCE_RE.sub("", text).strip()
    try:
        data = json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise LLMError("LLM response contained no JSON object")
        try:
            data = json.loads(text[start : end + 1])
        except ValueError as exc:
            raise LLMError(f"LLM returned invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMError("LLM JSON is not an object")
    return data


class OpenRouterLLM:
    def __init__(
        self,
        api_key: str,
        model: str | None = None,
        *,
        base_url: str = OPENROUTER_URL,
        timeout: float = 60.0,
        max_tokens: int = 2048,
        max_attempts: int = 3,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model or os.environ.get("OPENROUTER_MODEL") or DEFAULT_MODEL
        self.base_url = base_url
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.max_attempts = max_attempts
        self._transport = transport

    @classmethod
    def from_env(cls) -> "OpenRouterLLM":
        return cls(os.environ.get("OPENROUTER_API_KEY", ""), os.environ.get("OPENROUTER_MODEL"))

    async def complete_turn(self, messages: list[dict], schema: dict) -> dict:
        if not self.api_key:
            raise LLMError("OPENROUTER_API_KEY is not set")
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "reasoning": {"enabled": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "agent_turn", "strict": False, "schema": schema},
            },
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        last_error: Exception | None = None
        async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as client:
            for attempt in range(self.max_attempts):
                try:
                    resp = await client.post(self.base_url, headers=headers, json=payload)
                except httpx.TransportError as exc:
                    last_error = exc
                    if attempt + 1 < self.max_attempts:
                        await asyncio.sleep(0.5 * (2**attempt) * random.uniform(0.5, 1.5))
                        continue
                    raise LLMError(f"OpenRouter unreachable: {exc}") from exc
                if resp.status_code in RETRYABLE_STATUS:
                    last_error = LLMError(f"OpenRouter returned {resp.status_code}")
                    if attempt + 1 < self.max_attempts:
                        await asyncio.sleep(0.5 * (2**attempt) * random.uniform(0.5, 1.5))
                        continue
                    raise last_error
                if resp.status_code >= 400:
                    raise LLMError(f"OpenRouter returned {resp.status_code}: {resp.text[:300]}")
                try:
                    body = resp.json()
                except ValueError as exc:
                    raise LLMError("OpenRouter returned non-JSON body") from exc
                choices = body.get("choices") or []
                if not choices:
                    raise LLMError("OpenRouter response had no choices")
                content = (choices[0].get("message") or {}).get("content")
                if not content:
                    last_error = LLMError("LLM returned empty content")
                    continue
                return _extract_json(content)
        raise last_error or LLMError("LLM call failed")
