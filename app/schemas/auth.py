from pydantic import BaseModel


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class TokenPayload(BaseModel):
    sub: str
    exp: int


class UserMeResponse(BaseModel):
    """Authenticated user identity derived from the Supabase access token."""

    sub: str
    email: str | None = None
    role: str | None = None
    aud: str | None = None
