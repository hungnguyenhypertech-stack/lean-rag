"""Wire envelope: `{"ok": true, "data", "meta"}` / `{"ok": false, "error": {...}}` + exception handlers."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.errors import AppError
from app.obs import request_id_var

log = logging.getLogger(__name__)


def ok(data: Any = None, **meta: Any) -> dict[str, Any]:
    return {"ok": True, "data": data, "meta": {"request_id": request_id_var.get(), **meta}}


def error_response(status: int, error: dict[str, Any]) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"ok": False, "error": error, "meta": {"request_id": request_id_var.get()}},
    )


_HTTP_TYPES = {
    404: ("route.not_found", "Check the path and method; GET /docs lists every endpoint."),
    405: ("route.method_not_allowed", "Check the HTTP method; GET /docs lists every endpoint."),
    413: ("upload.too_large", "Split the document or ask an admin to raise MAX_UPLOAD_MB."),
}


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError) -> JSONResponse:
        return error_response(exc.status_code, exc.to_dict())

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        fields = [
            {"loc": ".".join(str(p) for p in e["loc"]), "msg": e["msg"]} for e in exc.errors()
        ]
        return error_response(
            422,
            {
                "type": "request.validation",
                "message": "The request body or parameters are invalid.",
                "hint": "Fix the listed fields and retry.",
                "retry": False,
                "details": {"fields": fields},
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        type_, hint = _HTTP_TYPES.get(exc.status_code, ("http.error", None))
        return error_response(
            exc.status_code,
            {"type": type_, "message": str(exc.detail), "hint": hint, "retry": False},
        )

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error")
        return error_response(
            500,
            {
                "type": "internal.error",
                "message": "Unexpected server error.",
                "hint": "Retry once; if it persists, report the request_id from meta.",
                "retry": True,
            },
        )
