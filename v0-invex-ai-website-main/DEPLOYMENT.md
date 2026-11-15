# Deployment

## Frontend (Vercel)
- Set environment variables in the Vercel project:
  - `NEXT_PUBLIC_API_URL` (backend base URL + `/api/v1`)
  - `NEXT_PUBLIC_SUPABASE_URL`
  - `NEXT_PUBLIC_SUPABASE_ANON_KEY`
  - `SUPABASE_SERVICE_ROLE_KEY` (server-only)
  - `ADMIN_USERNAME`, `ADMIN_PASSWORD`
- Deploy via Vercel Git integration or `vercel --prod`.

## Backend
- Build: `docker build -t invex-backend .`
- Run: `docker compose up -d` (requires `.env`).
- Ensure `ENVIRONMENT=production`, strong `SECRET_KEY`, `SUPABASE_URL`, `DATABASE_URL`, `CORS_ORIGINS`, `RATE_LIMIT_TRUSTED_PROXIES`.

## Rollback
- Revert the Git commit and redeploy; Vercel keeps previous deployments.
- Backend: `docker compose down && docker compose up -d` with previous image tag.