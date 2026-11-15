"""Supabase JWT authentication utilities.

Under the approved architecture (Option A) the backend does NOT issue tokens.
Authentication is owned by Supabase; this module only verifies the Supabase-
issued access token presented in the ``Authorization: Bearer <token>`` header.

Verification strategy (production-grade):
  1. If ``SUPABASE_URL`` is configured, verify against the project's JWKS
     (asymmetric keys, supports rotation without secret sharing).
  2. Otherwise, if ``SUPABASE_JWT_SECRET`` is configured, verify as HS256.
  3. In development/test environments with neither configured, fall back to a
     dev-only HS256 secret so the existing test suite (which mints tokens via
     :func:`create_access_token`) keeps working. This path is never used in
     production because ``SUPABASE_URL`` is required there.

The public dependency signatures (``get_current_user`` / ``get_current_user_optional``)
are unchanged, so the rest of the application and the tests are unaffected.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import PyJWKClient

from app.core.config import get_settings

logger = logging.getLogger(__name__)

settings = get_settings()
security = HTTPBearer(
    auto_error=False,
    description="Supabase JWT bearer token obtained from the Supabase session.",
)

_DEV_SECRET = "dev-insecure-secret-change-in-production"


def _hs_secret() -> str:
    if settings.SUPABASE_JWT_SECRET.strip():
        return settings.SUPABASE_JWT_SECRET
    if settings.is_production:
        return ""
    return _DEV_SECRET


def _issuer() -> str | None:
    url = settings.SUPABASE_URL.strip().rstrip("/")
    return f"{url}/auth/v1" if url else None


def _audience() -> str:
    return settings.SUPABASE_JWT_AUDIENCE or "authenticated"


def _verify_hs256(token: str) -> dict[str, object]:
    issuer = _issuer()
    options: dict[str, Any] = {"verify_aud": True}
    kwargs: dict[str, Any] = {
        "key": _hs_secret(),
        "algorithms": ["HS256"],
        "audience": _audience(),
        "options": options,
    }
    if issuer:
        kwargs["issuer"] = issuer
        options["verify_iss"] = True
    else:
        options["verify_iss"] = False
    try:
        return cast(dict[str, object], jwt.decode(token, **kwargs))
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired",
        )
    except (jwt.InvalidTokenError, jwt.PyJWTError):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
        )


def _verify_jwks(token: str) -> dict[str, object]:
    url = settings.SUPABASE_URL.strip().rstrip("/")
    jwks_url = f"{url}/auth/v1/.well-known/jwks.json"
    issuer = f"{url}/auth/v1"
    try:
        jwk_client = PyJWKClient(jwks_url, cache_keys=True)
        signing_key = jwk_client.get_signing_key_from_jwt(token)
        return cast(
            dict[str, object],
            jwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256", "ES256", "HS256"],
                audience=_audience(),
                issuer=issuer,
                options={"verify_aud": True, "verify_iss": True},
            ),
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired",
        )
    except (jwt.InvalidTokenError, jwt.PyJWTError):
        if settings.SUPABASE_JWT_SECRET:
            return _verify_hs256(token)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
        )
    except Exception:
        if settings.SUPABASE_JWT_SECRET:
            return _verify_hs256(token)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
        )


def decode_access_token(token: str) -> dict[str, object]:
    """Decode and validate a Supabase access token."""
    if settings.SUPABASE_URL.strip():
        return _verify_jwks(token)
    return _verify_hs256(token)


def create_access_token(subject: str, expires_delta: timedelta | None = None) -> str:
    """Dev/test compatibility helper.

    Production auth is owned by Supabase, so this should not be used in
    production. It is retained so the existing test suite (which mints tokens
    directly) keeps working in development environments.
    """
    if settings.is_production:
        raise RuntimeError(
            "create_access_token is disabled in production; "
            "authentication is owned by Supabase."
        )
    expire = datetime.now(UTC) + (
        expires_delta or timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    payload: dict[str, object] = {
        "sub": subject,
        "exp": expire,
        "aud": _audience(),
    }
    issuer = _issuer()
    if issuer:
        payload["iss"] = issuer
    return jwt.encode(payload, _hs_secret(), algorithm="HS256")


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> dict[str, object]:
    """FastAPI dependency that extracts and validates the current user."""
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
        )
    return decode_access_token(credentials.credentials)


async def get_current_user_optional(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> dict[str, object] | None:
    """Optional variant — returns None when no credentials are provided."""
    if credentials is None:
        return None
    return decode_access_token(credentials.credentials)