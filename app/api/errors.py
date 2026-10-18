"""Typed errors. Every message may be read by an AI agent deciding its next action,
so each error carries a stable `type`, a human message, an actionable `hint`, and `retry`."""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    status_code = 400
    type = "request.invalid"
    retry = False

    def __init__(
        self,
        message: str,
        *,
        hint: str | None = None,
        type: str | None = None,
        status_code: int | None = None,
        retry: bool | None = None,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.hint = hint
        if type is not None:
            self.type = type
        if status_code is not None:
            self.status_code = status_code
        if retry is not None:
            self.retry = retry
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        err: dict[str, Any] = {
            "type": self.type,
            "message": self.message,
            "hint": self.hint,
            "retry": self.retry,
        }
        if self.details:
            err["details"] = self.details
        return err


class NotFound(AppError):
    status_code = 404
    type = "resource.not_found"


class Conflict(AppError):
    status_code = 409
    type = "resource.conflict"


class ConfirmationRequired(AppError):
    status_code = 400
    type = "request.confirmation_required"

    def __init__(self, what: str):
        super().__init__(
            f"Deleting {what} is irreversible.",
            hint="Repeat the request with ?confirm=true if you really mean it.",
        )


class PayloadTooLarge(AppError):
    status_code = 413
    type = "upload.too_large"


class ProviderUnavailable(AppError):
    status_code = 503
    type = "provider.unavailable"
    retry = True
