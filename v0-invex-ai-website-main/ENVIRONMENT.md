# Environment Variables

## Frontend (Next.js)
- `NEXT_PUBLIC_SUPABASE_URL` — Supabase project URL.
- `NEXT_PUBLIC_SUPABASE_ANON_KEY` — Supabase anon key.
- `SUPABASE_SERVICE_ROLE_KEY` — server-only service role key.
- `ADMIN_USERNAME`, `ADMIN_PASSWORD` — admin Basic Auth.
- `NEXT_PUBLIC_API_URL` — backend base URL including `/api/v1`.
- `NEXT_PUBLIC_FORECASTS_ENABLED` — optional, defaults to enabled.

## Backend (FastAPI)
See backend `.env.example`. Required in production: `ENVIRONMENT=production`, `DATABASE_URL`, `SECRET_KEY` (non-default), `SUPABASE_URL` (or `SUPABASE_JWT_SECRET`), `CORS_ORIGINS`.