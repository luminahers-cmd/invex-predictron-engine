"""Authentication identity endpoints.

The backend does not issue tokens (Supabase owns authentication). This router
exposes the authenticated identity derived from the Supabase access token so
the frontend can confirm a session and read the current user's claims.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, status

from app.auth.jwt import get_current_user
from app.schemas.auth import UserMeResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])


@router.get(
    "/me",
    response_model=UserMeResponse,
    status_code=status.HTTP_200_OK,
    summary="Get the current authenticated user",
    description=(
        "Return the identity claims embedded in the Supabase access token. "
        "Requires a valid Bearer token."
    ),
    responses={
        200: {"description": "Authenticated user identity", "model": UserMeResponse},
        401: {"description": "Not authenticated — missing or invalid token"},
    },
)
async def get_me(current_user: dict = Depends(get_current_user)) -> UserMeResponse:
    sub = current_user.get("sub")
    return UserMeResponse(
        sub=str(sub) if sub is not None else "",
        email=current_user.get("email") if isinstance(current_user.get("email"), str) else None,
        role=current_user.get("role") if isinstance(current_user.get("role"), str) else None,
        aud=current_user.get("aud") if isinstance(current_user.get("aud"), str) else None,
    )