from __future__ import annotations

import anthropic
import httpx2
import pytest

from app.providers.anthropic_llm import AnthropicLLM, map_anthropic_error
from app.providers.base import ChatMessage, GenOptions

MSGS = [
    ChatMessage("system", "You answer from sources."),
    ChatMessage("user", "q1"),
    ChatMessage("assistant", "a1"),
    ChatMessage("user", "q2"),
]


def params(model: str, opts: GenOptions = GenOptions(temperature=0.3)) -> dict:
    return AnthropicLLM(model, api_key="test").build_params(MSGS, opts)


def test_system_block_is_cached_and_separate():
    p = params("claude-sonnet-5")
    assert p["system"] == [{"type": "text", "text": "You answer from sources.", "cache_control": {"type": "ephemeral"}}]
    assert [m["role"] for m in p["messages"]] == ["user", "assistant", "user"]


def test_sonnet5_drops_temperature_and_disables_thinking():
    p = params("claude-sonnet-5")
    assert "temperature" not in p
    assert p["thinking"] == {"type": "disabled"}


def test_haiku_keeps_temperature_and_omits_thinking():
    p = params("claude-haiku-4-5")
    assert p["temperature"] == 0.3
    assert "thinking" not in p and "output_config" not in p


@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-fable-5-1"])
def test_always_thinking_models_use_low_effort(model):
    p = params(model)
    assert "thinking" not in p and p["output_config"] == {"effort": "low"} and "temperature" not in p


def test_opus5_can_disable_thinking():
    assert params("claude-opus-5")["thinking"] == {"type": "disabled"}


def test_thinking_on_is_adaptive():
    assert params("claude-sonnet-5", GenOptions(thinking=True))["thinking"] == {"type": "adaptive"}
    assert "thinking" not in params("claude-haiku-4-5", GenOptions(thinking=True))


def _status_error(cls, status: int):
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx2.Response(status, request=req), body=None)


@pytest.mark.parametrize(
    "cls,status,kind",
    [
        (anthropic.AuthenticationError, 401, "auth"),
        (anthropic.NotFoundError, 404, "not_found"),
        (anthropic.RateLimitError, 429, "rate_limited"),
        (anthropic.InternalServerError, 500, "server"),
    ],
)
def test_error_mapping(cls, status, kind):
    assert map_anthropic_error(_status_error(cls, status)).kind == kind


def test_timeout_maps_before_connection():
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    assert map_anthropic_error(anthropic.APITimeoutError(request=req)).kind == "timeout"
    assert map_anthropic_error(anthropic.APIConnectionError(request=req)).kind == "unreachable"
