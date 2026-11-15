# Operations

- Health: `GET /api/v1/health`, readiness: `GET /api/v1/health/readiness`.
- Logs are structured JSON with `request_id`.
- Rate limit: 100 req/60s per IP by default; configure `RATE_LIMIT_TRUSTED_PROXIES` behind a proxy.
- Database migrations: run `alembic upgrade head` before serving new versions.