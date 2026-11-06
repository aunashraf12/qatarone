"""Machine-readable error responses.

Every error has the shape::

    {"error": {"code": "unknown_task", "message": "...", "details": [...]}}

Stack traces are logged server-side only. Request bodies and offending input
values are never logged or echoed (they may contain personal facts).
"""
from __future__ import annotations

from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import logger


class ErrorDetail(BaseModel):
    loc: str = Field(description="Dotted location of the problem, e.g. 'body.action.task_id'.")
    type: str = Field(description="Machine-readable problem type.")
    msg: str = Field(description="Human-readable explanation.")


class ErrorBody(BaseModel):
    code: str = Field(description="Stable error code for the frontend to switch on.")
    message: str = Field(description="Short message suitable for display.")
    details: list[ErrorDetail] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error: ErrorBody


class ApiError(Exception):
    """Raised by the service layer; converted to an ``ErrorResponse``."""

    def __init__(self, status_code: int, code: str, message: str, details: Optional[list[dict[str, Any]]] = None):
        super().__init__(message)
        self.status_code, self.code, self.message = status_code, code, message
        self.details = [ErrorDetail(**d) for d in details or []]


def _response(status: int, code: str, message: str, details: Optional[list[ErrorDetail]] = None) -> JSONResponse:
    body = ErrorResponse(error=ErrorBody(code=code, message=message, details=details or []))
    return JSONResponse(status_code=status, content=body.model_dump())


def _validation_code(errors: list[dict[str, Any]]) -> tuple[int, str, str]:
    types = {e.get("type") for e in errors}
    if "json_invalid" in types:
        return 400, "invalid_json", "The request body is not valid JSON."
    for e in errors:
        loc = tuple(str(p) for p in e.get("loc", ()))
        if "action" in loc and e.get("type") in ("union_tag_invalid", "union_tag_not_found"):
            return 422, "unsupported_action", "Unsupported or missing action type."
    if any(len(e.get("loc", ())) > 1 and e["loc"][1] == "state" for e in errors):
        return 422, "invalid_state", "The journey state snapshot is invalid."
    return 422, "validation_error", "The request is invalid."


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return _response(exc.status_code, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = list(exc.errors())
        status, code, message = _validation_code(errors)
        details = [ErrorDetail(loc=".".join(str(p) for p in e.get("loc", ())), type=str(e.get("type", "invalid")),
                               msg=str(e.get("msg", "Invalid value"))) for e in errors]  # 'input' deliberately dropped
        return _response(status, code, message, details)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return _response(exc.status_code, code, str(exc.detail))

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return _response(500, "internal_error", "An internal error occurred while planning the journey.")
