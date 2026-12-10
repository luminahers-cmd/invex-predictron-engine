from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    APP_NAME: str = "InveX AI Backend"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = False

    DATABASE_URL: str = "postgresql+asyncpg://postgres@localhost:5432/invex"
    DATABASE_ECHO: bool = False

    # Legacy (kept for backwards compatibility with dev/test token minting).
    # Production auth uses Supabase JWTs (see SUPABASE_* below).
    SECRET_KEY: str = "CHANGE_ME_IN_PRODUCTION"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    ALGORITHM: str = "HS256"

    # --- Supabase authentication (Option A) -------------------------------
    # Base URL of the Supabase project, e.g. https://<ref>.supabase.co
    SUPABASE_URL: str = ""
    # Expected JWT audience. Supabase access tokens use "authenticated".
    SUPABASE_JWT_AUDIENCE: str = "authenticated"
    # Optional HS256 shared secret fallback (Supabase project JWT secret).
    # Prefer JWKS (derived from SUPABASE_URL) in production; this is a
    # fallback for environments without JWKS access.
    SUPABASE_JWT_SECRET: str = ""

    CORS_ORIGINS: list[str] = ["http://localhost:3000", "https://*.vercel.app"]

    PREDICTRON_ENGINE_URL: str = "http://localhost:8001"
    PREDICTRON_API_KEY: str = ""

    API_V1_PREFIX: str = "/api/v1"

    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_REQUESTS: int = 100
    RATE_LIMIT_WINDOW_SECONDS: int = 60
    RATE_LIMIT_TRUSTED_PROXIES: list[str] = []
    RATE_LIMIT_MAX_TRACKED_CLIENTS: int = 100_000
    BATCH_DISTRIBUTED: bool = False
    BATCH_REDIS_URL: str = ""
    BATCH_MAX_CONCURRENT: int = 10
    BATCH_MAX_ITEMS_PER_JOB: int = 50
    BATCH_JOB_TTL_SECONDS: int = 86_400  # 24 hours
    BATCH_ORPHAN_TIMEOUT_SECONDS: int = 3600  # 1 hour
    BATCH_RETRY_LIMIT: int = 3
    BATCH_POLL_INTERVAL_SECONDS: float = 1.0
    BATCH_MAX_ACTIVE_JOBS_PER_OWNER: int = 10
    BATCH_MAX_ACTIVE_JOBS_GLOBAL: int = 100

    REQUEST_ID_HEADER: str = "X-Request-ID"

    FORECAST_ENABLED: bool = False
    FORECAST_DEFAULT_HORIZON_DAYS: int = 365

    MONITOR_STALE_AFTER_DAYS: int = 365
    MONITOR_REANALYSIS_SNAPSHOT_MAX_AGE_DAYS: int = 365
    MONITOR_DEFAULT_ROLLING_WINDOW: int = 30
    MONITOR_HISTORY_DIR: str = "data/monitor_history"

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": True,
        "extra": "ignore",
    }

    @property
    def is_production(self) -> bool:
        """Return True when running in the production environment."""
        return self.ENVIRONMENT.strip().lower() == "production"

    def validate_required(self) -> None:
        errors: list[str] = []
        warnings: list[str] = []
        if self.is_production and self.SECRET_KEY in ("", "CHANGE_ME_IN_PRODUCTION"):
            errors.append(
                "SECRET_KEY is insecure for production — set a strong, "
                "non-default value when ENVIRONMENT=production"
            )
        elif self.SECRET_KEY == "CHANGE_ME_IN_PRODUCTION":
            warnings.append("SECRET_KEY is still set to the default value — change for production")
        if not self.DATABASE_URL:
            errors.append("DATABASE_URL is not configured")
        # Production authentication is owned by Supabase (Option A). The
        # backend must never fall back to the development JWT path in
        # production, so at least one Supabase auth source is required.
        if self.is_production and not (
            self.SUPABASE_URL.strip() or self.SUPABASE_JWT_SECRET.strip()
        ):
            errors.append(
                "SUPABASE_URL or SUPABASE_JWT_SECRET must be configured in "
                "production (Supabase authentication)"
            )
        if self.ENVIRONMENT.strip().lower() not in ("development", "production"):
            errors.append(
                f"ENVIRONMENT must be 'development' or 'production', got {self.ENVIRONMENT!r}"
            )
        if errors:
            raise RuntimeError(
                "Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
            )
        for w in warnings:
            import logging
            logging.getLogger(__name__).warning("Configuration warning: %s", w)


@lru_cache
def get_settings() -> Settings:
    return Settings()
