"""In-memory, resumable event log per assistant message.

Generation runs as an `asyncio.Task` that appends events; any number of SSE readers follow the log
from an offset and are woken by an `asyncio.Condition` — no polling loops (WeKnora polls every
100–300 ms, `stream.go:165,339`). A reader that reconnects passes the last event id it saw.

Single-process by design (PLAN §6): move to a `stream_events` table only when scaling out.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Event:
    id: int  # 1-based, strictly increasing per message
    type: str
    data: dict[str, Any]


@dataclass
class EventLog:
    message_id: str
    events: list[Event] = field(default_factory=list)
    closed: bool = False
    closed_at: float | None = None
    _cond: asyncio.Condition = field(default_factory=asyncio.Condition)

    async def append(self, type: str, data: dict[str, Any] | None = None) -> Event:
        async with self._cond:
            if self.closed:
                raise RuntimeError(f"event log {self.message_id} is closed")
            ev = Event(id=len(self.events) + 1, type=type, data=data or {})
            self.events.append(ev)
            self._cond.notify_all()
            return ev

    async def close(self) -> None:
        async with self._cond:
            if not self.closed:
                self.closed = True
                self.closed_at = time.monotonic()
                self._cond.notify_all()

    async def read(self, after: int = 0, keepalive_s: float | None = None) -> AsyncIterator[Event | None]:
        """Yield events with id > `after` until the log is closed and drained.
        With `keepalive_s`, yields `None` after that long without events (for SSE pings)."""
        pos = max(0, after)
        while True:
            async with self._cond:
                try:
                    if keepalive_s is None:
                        await self._cond.wait_for(lambda p=pos: len(self.events) > p or self.closed)
                    else:
                        await asyncio.wait_for(
                            self._cond.wait_for(lambda p=pos: len(self.events) > p or self.closed), keepalive_s
                        )
                except TimeoutError:
                    batch, done = [], False
                else:
                    batch = self.events[pos:]
                    done = self.closed
            if not batch and not done:
                yield None  # keepalive
                continue
            for ev in batch:
                yield ev
            pos += len(batch)
            if done and pos >= len(self.events):
                return


class EventHub:
    """Registry of live logs + the generation tasks that feed them."""

    def __init__(self, ttl_s: float = 600.0):
        self.ttl_s = ttl_s
        self._logs: dict[str, EventLog] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._gc_task: asyncio.Task | None = None

    def create(self, message_id: str) -> EventLog:
        log = EventLog(message_id)
        self._logs[message_id] = log
        return log

    def get(self, message_id: str) -> EventLog | None:
        return self._logs.get(message_id)

    def attach_task(self, message_id: str, task: asyncio.Task) -> None:
        self._tasks[message_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(message_id, None))

    def task(self, message_id: str) -> asyncio.Task | None:
        return self._tasks.get(message_id)

    def gc(self, now: float | None = None) -> int:
        now = time.monotonic() if now is None else now
        stale = [m for m, lg in self._logs.items() if lg.closed and lg.closed_at and now - lg.closed_at > self.ttl_s]
        for m in stale:
            del self._logs[m]
        return len(stale)

    def start(self) -> None:
        async def loop() -> None:
            while True:
                await asyncio.sleep(max(5.0, self.ttl_s / 4))
                self.gc()

        self._gc_task = asyncio.create_task(loop())

    async def shutdown(self) -> None:
        if self._gc_task:
            self._gc_task.cancel()
        tasks = list(self._tasks.values())
        for t in tasks:
            t.cancel()
        with contextlib.suppress(Exception):
            await asyncio.gather(*tasks, return_exceptions=True)
