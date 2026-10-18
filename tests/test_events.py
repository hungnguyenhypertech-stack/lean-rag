from __future__ import annotations

import asyncio

import pytest

from app.streaming.events import EventHub, EventLog


async def drain(log: EventLog, after: int = 0) -> list[tuple[int, str]]:
    return [(e.id, e.type) async for e in log.read(after) if e is not None]


async def test_reader_sees_all_events_then_ends():
    log = EventLog("m")

    async def produce():
        for i in range(5):
            await log.append("answer", {"delta": str(i)})
            await asyncio.sleep(0)
        await log.close()

    reader = asyncio.create_task(drain(log))
    await produce()
    assert await reader == [(i, "answer") for i in range(1, 6)]


async def test_resume_after_offset_and_late_reader():
    log = EventLog("m")
    for t in ("init", "status", "references", "answer", "complete"):
        await log.append(t)
    await log.close()
    assert await drain(log, after=3) == [(4, "answer"), (5, "complete")]
    assert await drain(log, after=5) == []
    assert len(await drain(log)) == 5


async def test_concurrent_readers_get_identical_streams():
    log = EventLog("m")
    readers = [asyncio.create_task(drain(log)) for _ in range(3)]
    await asyncio.sleep(0)
    for i in range(20):
        await log.append("answer", {"i": i})
    await log.close()
    results = await asyncio.gather(*readers)
    assert results[0] == results[1] == results[2] and len(results[0]) == 20


async def test_keepalive_yields_none_while_idle():
    log = EventLog("m")
    got = []

    async def read():
        async for e in log.read(0, keepalive_s=0.02):
            got.append(e)
            if len(got) >= 2:
                break

    await asyncio.wait_for(read(), 1)
    assert got == [None, None]


async def test_append_after_close_fails():
    log = EventLog("m")
    await log.close()
    with pytest.raises(RuntimeError):
        await log.append("answer")


async def test_hub_gc_drops_old_closed_logs_only():
    hub = EventHub(ttl_s=10)
    a, b = hub.create("a"), hub.create("b")
    await a.close()
    assert hub.gc(now=a.closed_at + 5) == 0
    assert hub.gc(now=a.closed_at + 11) == 1
    assert hub.get("a") is None and hub.get("b") is b
