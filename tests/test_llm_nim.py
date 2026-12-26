"""NVIDIA NIM provider wiring + OpenRouter fallback."""

import httpx
import pytest

from src.agent.llm import LLMError, NIM_URL, OpenRouterLLM


async def test_nim_payload_disables_reasoning_and_uses_json_schema():
    captured = {}

    def handler(req: httpx.Request) -> httpx.Response:
        import json
        captured["url"] = str(req.url)
        captured["body"] = json.loads(req.content.decode())
        captured["auth"] = req.headers.get("Authorization", "")
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"reply_text":"12"}'}}]})

    llm = OpenRouterLLM(
        "nvapi-test-key", "nvidia/nemotron-3.5-lightning-30b-a3b",
        provider="nim", transport=httpx.MockTransport(handler),
    )
    out = await llm.complete_turn([{"role": "user", "content": "7+5?"}], {"type": "object"})
    assert out == {"reply_text": "12"}
    assert captured["url"].startswith(NIM_URL)
    assert captured["body"]["reasoning_effort"] == "none"
    assert captured["body"]["response_format"]["type"] == "json_schema"
    assert captured["body"]["stream"] is False
    assert captured["auth"] == "Bearer nvapi-test-key"


async def test_nim_failure_falls_back_to_openrouter():
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(str(req.url))
        if "nvidia.com" in str(req.url):
            return httpx.Response(500, json={"error": "down"})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok":true}'}}]})

    llm = OpenRouterLLM(
        "nvapi-test-key", provider="nim",
        fallback_api_key="sk-or-test", fallback_model="nvidia/nemotron-3.5-lightning:free",
        transport=httpx.MockTransport(handler), max_attempts=1,
    )
    out = await llm.complete_turn([{"role": "user", "content": "hi"}], {"type": "object"})
    assert out == {"ok": True}
    assert len(calls) == 2 and "openrouter.ai" in calls[1]
