# Runbook

## Troubleshooting
- 401 on protected calls: verify Supabase session and `NEXT_PUBLIC_API_URL`.
- CORS errors: ensure backend `CORS_ORIGINS` includes the frontend origin.
- Empty search results: dataset may be absent in deployment.
- Forecasts disabled: set `FORECAST_ENABLED=true` on backend and `NEXT_PUBLIC_FORECASTS_ENABLED` on frontend.

## Production checklist
- [ ] `ENVIRONMENT=production`
- [ ] Strong `SECRET_KEY`
- [ ] `SUPABASE_URL` set
- [ ] `CORS_ORIGINS` matches frontend domain
- [ ] `RATE_LIMIT_TRUSTED_PROXIES` set if behind proxy
- [ ] Migrations applied
- [ ] Health check returns 200