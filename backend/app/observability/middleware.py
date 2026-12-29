"""Observability middleware, sliding-window rate limiter, and error handlers.

Provides:
- `RequestIDMiddleware`: attaches/propagates `X-Request-ID`, binds the
  `request_id` contextvar, and emits structured JSON request summaries with
  status code and latency.
- `RateLimitMiddleware`: async in-memory sliding-window rate limiter keyed by
  user/bearer-token fingerprint or client IP, returning HTTP 429 with `ApiError`
  JSON and a `Retry-After` header.
- `install_error_handlers(app)`: uniform `ApiError` JSON responses for
  `HTTPException`, `RequestValidationError`, and unhandled exceptions without
  leaking stack traces in production.
- `install_observability(app)`: single idempotent setup hook for `app/main.py`.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
import time
from collections import deque
from typing import Iterable
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.types import ASGIApp

from app.core.config import get_settings
from app.core.schemas import ApiError
from app.observability.logging import (
    configure_logging,
    get_request_id,
    reset_request_id,
    set_request_id,
)
from app.observability.redaction import redact_data, redact_text

logger = logging.getLogger("agentforge.observability.http")

_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._\-]{1,128}$")
_DEFAULT_EXEMPT_PATHS: frozenset[str] = frozenset(
    {"/health", "/api/observability/health", "/docs", "/redoc", "/openapi.json"}
)


def _sanitize_request_id(header_value: str | None) -> str:
    if header_value:
        candidate = header_value.strip()
        if _SAFE_REQUEST_ID_RE.match(candidate):
            return candidate
    return str(uuid4())


def _extract_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        first = forwarded.split(",", 1)[0].strip()
        if first:
            return first
    return request.client.host if request.client else "unknown"


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Attach/propagate `X-Request-ID` and log structured JSON request summaries."""

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        req_id = _sanitize_request_id(request.headers.get("x-request-id"))
        request.state.request_id = req_id
        token = set_request_id(req_id)
        started = time.perf_counter()
        client_ip = _extract_client_ip(request)
        path = request.url.path
        safe_query = redact_text(request.url.query) if request.url.query else ""

        try:
            response = await call_next(request)
        except Exception:
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.exception(
                "HTTP request failed with unhandled exception",
                extra={
                    "request_id": req_id,
                    "method": request.method,
                    "path": path,
                    "query": safe_query,
                    "status_code": 500,
                    "latency_ms": latency_ms,
                    "client_ip": client_ip,
                },
            )
            reset_request_id(token)
            raise

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        logger.info(
            "HTTP request completed",
            extra={
                "request_id": req_id,
                "method": request.method,
                "path": path,
                "query": safe_query,
                "status_code": response.status_code,
                "latency_ms": latency_ms,
                "client_ip": client_ip,
                "user_agent": request.headers.get("user-agent", ""),
            },
        )
        reset_request_id(token)
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Async in-memory sliding-window rate limiter per user or client IP."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        max_requests: int = 120,
        window_seconds: float = 60.0,
        exempt_paths: Iterable[str] | None = None,
    ) -> None:
        super().__init__(app)
        if max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self.max_requests = max_requests
        self.window_seconds = float(window_seconds)
        self.exempt_paths = (
            frozenset(exempt_paths) if exempt_paths is not None else _DEFAULT_EXEMPT_PATHS
        )
        self._buckets: dict[str, deque[float]] = {}
        self._lock = asyncio.Lock()
        self._last_cleanup = time.monotonic()

    def _client_key(self, request: Request) -> str:
        user_id = getattr(request.state, "user_id", None)
        if user_id:
            return f"user:{user_id}"

        auth_header = request.headers.get("authorization", "").strip()
        if auth_header.lower().startswith("bearer ") and len(auth_header) > 10:
            digest = hashlib.sha256(auth_header.encode("utf-8")).hexdigest()[:16]
            return f"token:{digest}"

        return f"ip:{_extract_client_ip(request)}"

    async def _check_and_record(self, key: str) -> tuple[bool, int, int]:
        """Return (allowed, remaining, reset_seconds)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds

        async with self._lock:
            if now - self._last_cleanup >= self.window_seconds:
                stale_keys = [
                    k for k, timestamps in self._buckets.items() if not timestamps or timestamps[-1] <= cutoff
                ]
                for stale in stale_keys:
                    del self._buckets[stale]
                self._last_cleanup = now

            bucket = self._buckets.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(math.ceil(self.window_seconds - (now - bucket[0]))))
                return False, 0, retry_after

            bucket.append(now)
            remaining = max(0, self.max_requests - len(bucket))
            reset_seconds = max(1, int(math.ceil(self.window_seconds - (now - bucket[0]))))
            return True, remaining, reset_seconds

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.method == "OPTIONS" or request.url.path in self.exempt_paths:
            return await call_next(request)

        key = self._client_key(request)
        allowed, remaining, reset_seconds = await self._check_and_record(key)
        if not allowed:
            unit = "second" if reset_seconds == 1 else "seconds"
            payload = ApiError(
                code="rate_limit_exceeded",
                message=(
                    f"Too many requests ({self.max_requests} per {int(self.window_seconds)}s limit). "
                    f"Please wait {reset_seconds} {unit} and try again."
                ),
                details={
                    "limit": self.max_requests,
                    "window_seconds": self.window_seconds,
                    "retry_after_seconds": reset_seconds,
                    "request_id": get_request_id(),
                },
            )
            logger.warning(
                "Request rate limited",
                extra={
                    "path": request.url.path,
                    "method": request.method,
                    "retry_after_seconds": reset_seconds,
                    "rate_limit_key": key,
                },
            )
            return JSONResponse(
                status_code=429,
                content=payload.model_dump(),
                headers={
                    "Retry-After": str(reset_seconds),
                    "X-RateLimit-Limit": str(self.max_requests),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(reset_seconds),
                },
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(self.max_requests)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-RateLimit-Reset"] = str(reset_seconds)
        return response


def _http_error_response(exc: HTTPException | StarletteHTTPException) -> JSONResponse:
    if isinstance(exc.detail, dict) and "code" in exc.detail and "message" in exc.detail:
        details = redact_data(exc.detail.get("details") or {})
        payload = ApiError(
            code=str(exc.detail["code"]),
            message=redact_text(str(exc.detail["message"])),
            details=details if isinstance(details, dict) else {"value": details},
        )
    else:
        payload = ApiError(
            code=f"http_{exc.status_code}",
            message=redact_text(str(exc.detail)),
            details={"request_id": get_request_id()} if get_request_id() else {},
        )
    headers = getattr(exc, "headers", None)
    return JSONResponse(
        status_code=exc.status_code,
        content=payload.model_dump(),
        headers=headers,
    )


def install_error_handlers(app: FastAPI) -> None:
    """Register global FastAPI exception handlers returning uniform `ApiError` JSON."""

    @app.exception_handler(HTTPException)
    async def fastapi_http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
        return _http_error_response(exc)

    @app.exception_handler(StarletteHTTPException)
    async def starlette_http_exception_handler(
        _: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return _http_error_response(exc)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        sanitized_errors = []
        for err in exc.errors():
            sanitized_errors.append(
                {
                    "loc": [str(part) for part in err.get("loc", ())],
                    "msg": redact_text(str(err.get("msg", "Invalid value"))),
                    "type": str(err.get("type", "value_error")),
                }
            )
        payload = ApiError(
            code="validation_error",
            message="Request validation failed.",
            details={
                "errors": sanitized_errors,
                "request_id": get_request_id(),
            },
        )
        return JSONResponse(status_code=422, content=payload.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        settings = get_settings()
        req_id = getattr(request.state, "request_id", None) or get_request_id()
        logger.error(
            "Unhandled server exception",
            exc_info=(type(exc), exc, exc.__traceback__),
            extra={"path": request.url.path, "method": request.method, "request_id": req_id},
        )
        details: dict[str, object] = {}
        if req_id:
            details["request_id"] = req_id
        if settings.APP_ENV in {"development", "test"}:
            details["error_type"] = type(exc).__name__

        payload = ApiError(
            code="internal_server_error",
            message="An unexpected internal error occurred.",
            details=details,
        )
        return JSONResponse(status_code=500, content=payload.model_dump())


def install_observability(
    app: FastAPI,
    *,
    log_level: str = "INFO",
    rate_limit_requests: int = 120,
    rate_limit_window_seconds: float = 60.0,
    enable_rate_limit: bool = True,
    exempt_paths: Iterable[str] | None = None,
) -> None:
    """Install structured logging, error handlers, rate limiting, and request ID middleware."""
    if getattr(app.state, "observability_installed", False):
        return

    configure_logging(level=log_level)
    install_error_handlers(app)

    # Starlette executes middleware LIFO: add RateLimit first so RequestID wraps it.
    if enable_rate_limit:
        app.add_middleware(
            RateLimitMiddleware,
            max_requests=rate_limit_requests,
            window_seconds=rate_limit_window_seconds,
            exempt_paths=exempt_paths,
        )
    app.add_middleware(RequestIDMiddleware)
    app.state.observability_installed = True
