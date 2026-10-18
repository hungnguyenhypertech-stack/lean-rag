"""Reject oversized request bodies *before* Starlette buffers the multipart form.

Checks `Content-Length` up front, and counts streamed bytes for chunked uploads; either way the
client gets a 413 envelope with the limit.
"""

from __future__ import annotations

import json

from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.obs import request_id_var


class _TooLarge(HTTPException):
    """An HTTPException so FastAPI's body parser re-raises it as-is (it wraps other errors in a 400);
    the envelope handler renders 413 as `upload.too_large`."""

    def __init__(self, max_bytes: int):
        super().__init__(413, f"Request body exceeds the {max_bytes // (1024 * 1024)} MB limit.")


class UploadLimitMiddleware:
    def __init__(self, app: ASGIApp, max_bytes: int, slack_bytes: int = 64 * 1024):
        self.app = app
        self.max_bytes = max_bytes
        # multipart framing adds a little on top of the file itself
        self.limit = max_bytes + slack_bytes

    async def _reject(self, send: Send) -> None:
        mb = self.max_bytes // (1024 * 1024)
        body = json.dumps(
            {
                "ok": False,
                "error": {
                    "type": "upload.too_large",
                    "message": f"Request body exceeds the {mb} MB limit.",
                    "hint": "Split the document or ask an admin to raise MAX_UPLOAD_MB.",
                    "retry": False,
                    "details": {"limit_bytes": self.max_bytes},
                },
                "meta": {"request_id": request_id_var.get()},
            }
        ).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()), (b"connection", b"close")],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH"):
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        cl = headers.get(b"content-length")
        if cl is not None and cl.isdigit() and int(cl) > self.limit:
            await self._reject(send)
            return

        received = 0
        started = False

        async def counting_receive() -> Message:
            nonlocal received
            msg = await receive()
            if msg["type"] == "http.request":
                received += len(msg.get("body", b""))
                if received > self.limit:
                    raise _TooLarge(self.max_bytes)
            return msg

        async def tracking_send(msg: Message) -> None:
            nonlocal started
            if msg["type"] == "http.response.start":
                started = True
            await send(msg)

        try:
            await self.app(scope, counting_receive, tracking_send)
        except _TooLarge:
            if not started:
                await self._reject(send)
