from __future__ import annotations

import json

import httpx
import pytest

from app.providers.base import ChatMessage, GenOptions, ProviderError, normalize_rerank_score
from app.providers.openai_compat import HttpReranker, OpenAICompatEmbedder, OpenAICompatLLM


def sse(*events: dict | str) -> bytes:
    lines = []
    for e in events:
        lines.append("data: " + (e if isinstance(e, str) else json.dumps(e)))
        lines.append("")
    return ("\n".join(lines) + "\n").encode()


def client_for(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://p/v1")


def delta(text: str | None = None, finish: str | None = None) -> dict:
    d = {} if text is None else {"content": text}
    return {"choices": [{"index": 0, "delta": d, "finish_reason": finish}]}


async def collect(llm, opts=GenOptions()):
    return [c async for c in llm.stream([ChatMessage("user", "hi")], opts)]


async def test_stream_parses_deltas_usage_and_duplicate_done():
    seen: dict = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.update(json.loads(req.content))
        body = sse(
            delta("Hel"), delta("lo"), delta(None, "stop"),
            {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
            "[DONE]", "[DONE]", delta("IGNORED"),
        )  # fmt: skip
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    llm = OpenAICompatLLM("http://p/v1", "m", client=client_for(handler), no_think_body={"reasoning_effort": "none"})
    chunks = await collect(llm, GenOptions(temperature=0.2, max_tokens=50))
    assert "".join(c.delta for c in chunks) == "Hello"
    dones = [c for c in chunks if c.done]
    assert len(dones) == 1
    assert dones[0].finish_reason == "stop" and dones[0].usage.input_tokens == 5
    assert seen["temperature"] == 0.2 and seen["max_tokens"] == 50 and seen["stream"] is True
    assert seen["reasoning_effort"] == "none"  # thinking off → no-think body merged


async def test_stream_length_finish_means_truncated():
    def handler(req):
        return httpx.Response(200, content=sse(delta("x", "length"), "[DONE]"))

    chunks = await collect(OpenAICompatLLM("http://p/v1", "m", client=client_for(handler)))
    assert chunks[-1].finish_reason == "length"


async def test_thinking_on_skips_no_think_body():
    seen: dict = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    llm = OpenAICompatLLM("http://p/v1", "m", client=client_for(handler), no_think_body={"reasoning_effort": "none"})
    out = await llm.complete([ChatMessage("user", "hi")], GenOptions(thinking=True))
    assert out.text == "ok" and "reasoning_effort" not in seen and "temperature" not in seen


@pytest.mark.parametrize(
    "status,kind", [(401, "auth"), (403, "forbidden"), (404, "not_found"), (429, "rate_limited"), (502, "server"), (400, "other")]
)
async def test_http_errors_are_mapped(status, kind):
    llm = OpenAICompatLLM("http://p/v1", "m", client=client_for(lambda r: httpx.Response(status, text="nope")))
    with pytest.raises(ProviderError) as ei:
        await llm.complete([ChatMessage("user", "hi")])
    assert ei.value.kind == kind and ei.value.status == status
    with pytest.raises(ProviderError) as ei:
        await collect(llm)
    assert ei.value.kind == kind


async def test_connect_error_is_unreachable():
    def handler(req):
        raise httpx.ConnectError("Connection refused")

    emb = OpenAICompatEmbedder("http://p/v1", "e", client=client_for(handler))
    with pytest.raises(ProviderError) as ei:
        await emb.embed(["a"])
    assert ei.value.kind == "unreachable" and ei.value.retryable


async def test_embed_prefixes_batches_and_input_type():
    bodies: list[dict] = []

    def handler(req):
        body = json.loads(req.content)
        bodies.append(body)
        # return out of order to check we sort by index
        data = [{"index": i, "embedding": [float(i), 1.0]} for i in range(len(body["input"]))][::-1]
        return httpx.Response(200, json={"data": data})

    emb = OpenAICompatEmbedder(
        "http://p/v1", "e", batch_size=2, query_prefix="q: ", document_prefix="d: ",
        input_type_field="input_type", input_type_query="search_query", client=client_for(handler),
    )  # fmt: skip
    vecs = await emb.embed(["a", "b", "c"], kind="document")
    assert [v[0] for v in vecs] == [0.0, 1.0, 0.0]
    assert [b["input"] for b in bodies] == [["d: a", "d: b"], ["d: c"]]
    await emb.embed(["x"], kind="query")
    assert bodies[-1]["input"] == ["q: x"] and bodies[-1]["input_type"] == "search_query"


async def test_embed_count_mismatch_is_rejected():
    emb = OpenAICompatEmbedder(
        "http://p/v1", "e", client=client_for(lambda r: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]}))
    )
    with pytest.raises(ProviderError) as ei:
        await emb.embed(["a", "b"])
    assert ei.value.kind == "bad_response"


async def test_rerank_tei_and_cohere_formats():
    tei = HttpReranker("tei", "http://r", client=client_for(lambda r: httpx.Response(200, json=[{"index": 1, "score": 0.9}, {"index": 0, "score": 0.1}])))
    res = await tei.rerank("q", ["a", "b"])
    assert [r.index for r in res] == [1, 0]

    def cohere(req):
        body = json.loads(req.content)
        assert body["documents"] == ["a", "b"] and body["model"] == "m"
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 3.0}, {"index": 1, "relevance_score": -3.0}]})

    res = await HttpReranker("cohere", "http://r", model="m", client=client_for(cohere)).rerank("q", ["a", "b"])
    assert res[0].index == 0 and 0.9 < res[0].score < 1.0 and res[1].score < 0.1  # logits squashed


def test_normalize_rerank_score():
    assert normalize_rerank_score(0.42) == 0.42
    assert normalize_rerank_score(0.0) == 0.0
    assert normalize_rerank_score(10) > 0.99
    assert normalize_rerank_score(-10) < 0.01
