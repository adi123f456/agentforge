"""Async Supabase JWT authentication dependency for FastAPI routes.

Verifies incoming `Authorization: Bearer <jwt>` headers using either:
1. Local HS256 signature and expiration verification via `SUPABASE_JWT_SECRET`
   (implemented with Python's standard library to stay dependency-light), or
2. Live token introspection against Supabase Auth (`GET /auth/v1/user`).

All unauthenticated or invalid requests fail closed with HTTP 401. Local
unauthenticated access is only allowed when BOTH `APP_ENV=development` AND
`DEV_AUTH_BYPASS=true`.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any

import httpx
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import Settings, get_settings
from app.core.schemas import UserProfile

_bearer_scheme = HTTPBearer(auto_error=False)


def _unauthorized(message: str, code: str = "unauthorized") -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={"code": code, "message": message},
        headers={"WWW-Authenticate": "Bearer"},
    )


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode((segment + padding).encode("ascii"))


def verify_hs256_jwt(token: str, secret: str) -> dict[str, Any]:
    """Validate an HS256 JWT signature and `exp` claim, returning its payload."""
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed JWT structure.")

    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        signature = _b64url_decode(sig_b64)
    except Exception as exc:
        raise ValueError("Unable to decode JWT segments.") from exc

    if header.get("alg") != "HS256":
        raise ValueError(f"Unsupported JWT algorithm: {header.get('alg')!r}.")

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(signature, expected):
        raise ValueError("Invalid JWT signature.")

    exp = payload.get("exp")
    if exp is not None and float(exp) < time.time():
        raise ValueError("JWT has expired.")

    if not payload.get("sub"):
        raise ValueError("JWT is missing subject (`sub`) claim.")

    return payload


async def _verify_via_supabase_api(token: str, settings: Settings) -> UserProfile:
    """Validate a bearer token by calling Supabase's `/auth/v1/user` endpoint."""
    api_key = settings.SUPABASE_ANON_KEY or settings.SUPABASE_SERVICE_ROLE_KEY
    headers = {
        "Authorization": f"Bearer {token}",
        "apikey": api_key,
    }
    url = f"{settings.SUPABASE_URL}/auth/v1/user"

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(url, headers=headers)
    except httpx.HTTPError as exc:
        raise _unauthorized(f"Auth verification service unreachable: {exc}", code="auth_unavailable") from exc

    if response.status_code != 200:
        raise _unauthorized("Invalid or expired Supabase access token.")

    data = response.json()
    user_id = data.get("id")
    email = data.get("email") or ""
    if not user_id:
        raise _unauthorized("Supabase user payload missing id.")

    user_meta = data.get("user_metadata") or {}
    role = data.get("role") if data.get("role") in {"user", "admin"} else "user"
    return UserProfile(
        id=str(user_id),
        email=str(email),
        display_name=user_meta.get("display_name") or user_meta.get("full_name"),
        role=role,
        metadata=user_meta,
    )


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    settings: Settings = Depends(get_settings),
) -> UserProfile:
    """Resolve and verify the authenticated `UserProfile` for a FastAPI request."""
    if credentials is None or not credentials.credentials:
        if settings.is_dev_auth_bypass_active:
            return UserProfile(
                id=settings.DEV_USER_ID,
                email=settings.DEV_USER_EMAIL,
                display_name="Developer",
                role="user",
                metadata={"auth_mode": "dev_bypass"},
            )
        raise _unauthorized("Authentication required. Provide a Bearer token.")

    token = credentials.credentials.strip()

    if settings.SUPABASE_JWT_SECRET:
        try:
            payload = verify_hs256_jwt(token, settings.SUPABASE_JWT_SECRET)
        except ValueError as exc:
            raise _unauthorized(str(exc), code="invalid_token") from exc
        user_meta = payload.get("user_metadata") or {}
        role_claim = payload.get("app_role") or payload.get("role")
        role = role_claim if role_claim in {"user", "admin"} else "user"
        return UserProfile(
            id=str(payload["sub"]),
            email=str(payload.get("email") or ""),
            display_name=user_meta.get("display_name") or user_meta.get("full_name"),
            role=role,
            metadata=user_meta,
        )

    if settings.is_supabase_configured:
        return await _verify_via_supabase_api(token, settings)

    raise _unauthorized(
        "Authentication backend is not configured. Set SUPABASE_JWT_SECRET or SUPABASE_URL.",
        code="auth_not_configured",
    )
