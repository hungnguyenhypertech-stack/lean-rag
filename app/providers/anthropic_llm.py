"""Anthropic (Claude) LLM adapter over the official async SDK.

- The system prompt goes in one `system` block with `cache_control`, so a byte-stable system
  prompt (harness rule 5) is served from the prompt cache.
- Model-specific request rules (see the Claude API notes):
  * Sonnet 5 / Opus 5 / Opus 4.7–4.8 reject sampling params (`temperature` → 400), so it is dropped.
  * "thinking off": Sonnet 5 / Opus 4.x / Opus 5 take `{"type": "disabled"}`; Opus 5.5 / Fable / Mythos
    can't disable thinking, so we omit it and ask for `effort: low`; Haiku 4.5 and older run without
    thinking when the param is omitted.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from typing import Any

import anthropic

from app.providers.base import ChatMessage, Completion, GenOptions, ProviderError, StreamChunk, Usage

_NO_SAMPLING = re.compile(r"claude-(sonnet-5|opus-5|opus-4-[78]|fable|mythos)")
_THINKING_ALWAYS_ON = re.compile(r"claude-(opus-5-5|fable|mythos)")
_THINKING_DISABLE_OK = re.compile(r"claude-(sonnet-5|opus-5(?!-5)|opus-4-[678]|sonnet-4-6)")
_ADAPTIVE_OK = re.compile(r"claude-(sonnet-5|opus-5|opus-4-[678]|sonnet-4-6|fable|mythos)")

_STOP = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "refusal": "refusal",
}


def map_anthropic_error(exc: Exception) -> ProviderError:
    name = "anthropic"
    # Most specific first: APITimeoutError subclasses APIConnectionError.
    if isinstance(exc, anthropic.AuthenticationError):
        return ProviderError(name, "auth", exc.message, status=401)
    if isinstance(exc, anthropic.PermissionDeniedError):
        return ProviderError(name, "forbidden", exc.message, status=403)
    if isinstance(exc, anthropic.NotFoundError):
        return ProviderError(name, "not_found", exc.message, status=404)
    if isinstance(exc, anthropic.RateLimitError):
        return ProviderError(name, "rate_limited", exc.message, status=429)
    if isinstance(exc, anthropic.APIStatusError):
        kind = "server" if exc.status_code >= 500 else "other"
        return ProviderError(name, kind, exc.message, status=exc.status_code)
    if isinstance(exc, anthropic.APITimeoutError):
        return ProviderError(name, "timeout", str(exc))
    if isinstance(exc, anthropic.APIConnectionError):
        return ProviderError(name, "unreachable", str(exc))
    return ProviderError(name, "other", repr(exc))


class AnthropicLLM:
    name = "anthropic"

    def __init__(
        self,
        model: str,
        api_key: str = "",
        base_url: str = "",
        timeout_s: float = 120.0,
        max_tokens: int = 4096,
        client: anthropic.AsyncAnthropic | None = None,
    ):
        self.model = model
        self.default_max_tokens = max_tokens
        self._client = client or anthropic.AsyncAnthropic(
            api_key=api_key or None,  # None → SDK resolves env / `ant auth login` profile
            base_url=base_url or None,
            timeout=timeout_s,
            max_retries=2,
        )

    def build_params(self, messages: list[ChatMessage], opts: GenOptions) -> dict[str, Any]:
        system_text = "\n\n".join(m.content for m in messages if m.role == "system")
        convo = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": opts.max_tokens or self.default_max_tokens,
            "messages": convo,
        }
        if system_text:
            params["system"] = [
                {"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}
            ]
        if opts.temperature is not None and not _NO_SAMPLING.search(self.model):
            params["temperature"] = opts.temperature
        if opts.stop:
            params["stop_sequences"] = list(opts.stop)

        if opts.thinking:
            if _ADAPTIVE_OK.search(self.model):
                params["thinking"] = {"type": "adaptive"}
        elif _THINKING_ALWAYS_ON.search(self.model):
            params["output_config"] = {"effort": "low"}
        elif _THINKING_DISABLE_OK.search(self.model):
            params["thinking"] = {"type": "disabled"}
        return params

    @staticmethod
    def _usage(u: Any) -> Usage:
        if u is None:
            return Usage()
        return Usage(
            input_tokens=getattr(u, "input_tokens", 0) or 0,
            output_tokens=getattr(u, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
        )

    async def stream(
        self, messages: list[ChatMessage], opts: GenOptions = GenOptions()
    ) -> AsyncIterator[StreamChunk]:
        try:
            async with self._client.messages.stream(**self.build_params(messages, opts)) as stream:
                async for event in stream:
                    if event.type == "content_block_delta" and event.delta.type == "text_delta":
                        if event.delta.text:
                            yield StreamChunk(delta=event.delta.text)
                final = await stream.get_final_message()
        except anthropic.APIError as e:
            raise map_anthropic_error(e) from e
        yield StreamChunk(
            done=True,
            finish_reason=_STOP.get(final.stop_reason or "end_turn", "other"),
            usage=self._usage(final.usage),
        )

    async def complete(self, messages: list[ChatMessage], opts: GenOptions = GenOptions()) -> Completion:
        try:
            msg = await self._client.messages.create(**self.build_params(messages, opts))
        except anthropic.APIError as e:
            raise map_anthropic_error(e) from e
        text = "".join(b.text for b in msg.content if b.type == "text")
        return Completion(
            text=text,
            finish_reason=_STOP.get(msg.stop_reason or "end_turn", "other"),
            usage=self._usage(msg.usage),
        )

    async def aclose(self) -> None:
        await self._client.close()
