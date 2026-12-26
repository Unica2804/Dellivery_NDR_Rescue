"""NVIDIA NIM LLM client (M3) with structured JSON output.

Primary provider: NVIDIA NIM (`https://integrate.api.nvidia.com/v1/chat/completions`)
with `reasoning_effort: "none"` — reasoning models otherwise spend 60-90s on
even trivial replies. Default model: nvidia/nemotron-3.5-lightning-30b-a3b.
Fallback provider: OpenRouter (OPENROUTER_API_KEY), used when NIM is unconfigured
or exhausted. Prompts are PII-masked by the caller; this module never logs them.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re

import httpx

NIM_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_NIM_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3.5-lightning:free"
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
    """Structured LLM client supporting NIM (primary) and OpenRouter (fallback).

    Kept under the original class name so app wiring and tests are unchanged.
    """

    def __init__(
        self,
        api_key: str,
        model: str | None = None,
        *,
        base_url: str | None = None,
        provider: str | None = None,
        timeout: float = 25.0,
        max_tokens: int = 1024,
        max_attempts: int = 2,
        transport: httpx.AsyncBaseTransport | None = None,
        fallback_api_key: str | None = None,
        fallback_model: str | None = None,
    ) -> None:
        self.provider = (provider or ("nim" if api_key.startswith("nvapi-") else "openrouter")).lower()
        if self.provider == "nim":
            self.api_key = api_key
            self.model = model or os.environ.get("NVIDIA_NIM_MODEL") or DEFAULT_NIM_MODEL
            self.base_url = base_url or NIM_URL
        else:
            self.api_key = api_key
            self.model = model or os.environ.get("OPENROUTER_MODEL") or DEFAULT_OPENROUTER_MODEL
            self.base_url = base_url or OPENROUTER_URL
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.max_attempts = max_attempts
        self._transport = transport
        self.fallback_api_key = fallback_api_key
        self.fallback_model = fallback_model
        # Runtime counters for quota/rate-limit visibility (no prompt content).
        self.stats = {"primary_calls": 0, "fallback_calls": 0, "errors": 0}

    @classmethod
    def from_env(cls) -> "OpenRouterLLM":
        nim_key = os.environ.get("NVIDIA_NIM_API_KEY", "")
        if nim_key:
            return cls(
                nim_key,
                os.environ.get("NVIDIA_NIM_MODEL"),
                provider="nim",
                fallback_api_key=os.environ.get("OPENROUTER_API_KEY", ""),
                fallback_model=os.environ.get("OPENROUTER_MODEL"),
            )
        return cls(os.environ.get("OPENROUTER_API_KEY", ""), os.environ.get("OPENROUTER_MODEL"))

    def _payload(self, messages: list[dict], schema: dict) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "stream": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "agent_turn", "strict": False, "schema": schema},
            },
        }
        if self.provider == "nim":
            # Without this, NIM's reasoning models spend 60-90s on a one-line reply.
            payload["reasoning_effort"] = "none"
        else:
            payload["reasoning"] = {"enabled": False}
        return payload

    async def _call_provider(
        self, api_key: str, model: str, base_url: str,
        messages: list[dict], schema: dict,
    ) -> dict:
        provider = "nim" if api_key.startswith("nvapi-") else "openrouter"
        body = {**self._payload(messages, schema), "model": model}
        if provider == "nim":
            body["reasoning_effort"] = "none"
            body.pop("reasoning", None)
        else:
            body["reasoning"] = {"enabled": False}
            body.pop("reasoning_effort", None)
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                   "Accept": "application/json"}
        last_error: Exception | None = None
        async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as client:
            for attempt in range(self.max_attempts):
                try:
                    resp = await client.post(base_url, headers=headers, json=body)
                except httpx.TransportError as exc:
                    last_error = exc
                    if attempt + 1 < self.max_attempts:
                        await asyncio.sleep(0.4 * (2**attempt) * random.uniform(0.5, 1.5))
                        continue
                    raise LLMError(f"LLM unreachable: {exc}") from exc
                if resp.status_code in RETRYABLE_STATUS:
                    last_error = LLMError(f"LLM returned {resp.status_code}")
                    if attempt + 1 < self.max_attempts:
                        await asyncio.sleep(0.4 * (2**attempt) * random.uniform(0.5, 1.5))
                        continue
                    raise last_error
                if resp.status_code >= 400:
                    raise LLMError(f"LLM returned {resp.status_code}: {resp.text[:200]}")
                try:
                    body_out = resp.json()
                except ValueError as exc:
                    raise LLMError("LLM returned non-JSON body") from exc
                choices = body_out.get("choices") or []
                if not choices:
                    raise LLMError("LLM response had no choices")
                content = (choices[0].get("message") or {}).get("content")
                if not content:
                    last_error = LLMError("LLM returned empty content")
                    continue
                return _extract_json(content)
        raise last_error or LLMError("LLM call failed")

    async def complete_turn(self, messages: list[dict], schema: dict) -> dict:
        if not self.api_key:
            raise LLMError("NVIDIA_NIM_API_KEY / OPENROUTER_API_KEY is not set")
        try:
            self.stats["primary_calls"] += 1
            return await self._call_provider(
                self.api_key, self.model, self.base_url, messages, schema
            )
        except Exception as exc:
            self.stats["errors"] += 1
            if self.provider == "nim" and self.fallback_api_key:
                self.stats["fallback_calls"] += 1
                return await self._call_provider(
                    self.fallback_api_key,
                    self.fallback_model or DEFAULT_OPENROUTER_MODEL,
                    OPENROUTER_URL,
                    messages,
                    schema,
                )
            raise exc
