# Security Policy

## Production Hardening Checklist

Before deploying **DocuMind AI** outside local development:

1. **Secrets & Keys**:
   - Never commit `.env` or API keys (`GEMINI_API_KEY`, `JWT_SECRET_KEY`, `POSTGRES_PASSWORD`, `N8N_ENCRYPTION_KEY`).
   - Generate a strong `JWT_SECRET_KEY` (`python -c "import secrets; print(secrets.token_hex(32))"`).
2. **RBAC Seed Passwords**:
   - Set `ADMIN_INITIAL_PASSWORD`, `ANALYST_INITIAL_PASSWORD`, `AUDITOR_INITIAL_PASSWORD`, and `N8N_INITIAL_PASSWORD` in `.env` so default demo credentials are never used in production.
3. **Database & Network Isolation**:
   - Keep PostgreSQL port `5432` unexposed on public interfaces (`docker-compose.yml` isolates it on `documind_net`).
   - Restrict `CORS_ALLOW_ORIGINS` to your production frontend origin.
   - Keep append-only triggers enabled on `audit_logs` (`0002_protect_audit_logs.py`).

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities.
Report security issues privately to the repository maintainer with reproduction steps and affected endpoints.
