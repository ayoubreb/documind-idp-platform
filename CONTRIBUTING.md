# Contributing to DocuMind AI

Thank you for your interest in contributing to **DocuMind AI**.

## Development Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\pip install -r backend/requirements.txt -r frontend/requirements.txt ruff pytest pytest-cov
# Linux / macOS:
# .venv/bin/pip install -r backend/requirements.txt -r frontend/requirements.txt ruff pytest pytest-cov
```

## Code Quality & Testing Requirements

All pull requests must pass static linting and maintain at least **80% backend test coverage**:

```bash
ruff check .
pytest --cov=backend/app --cov-fail-under=80 tests/
```

## Architecture Guidelines

- **Strict Pydantic v2 Contracts**: Keep `extra="forbid"` on extraction and API request schemas.
- **Database Migrations**: Any SQLAlchemy model change in `backend/app/models/entities.py` must be accompanied by an Alembic migration in `backend/alembic/versions/` and matching DDL updates in `backend/alembic/schema_postgres16.sql`.
- **RBAC Enforcement**: Protect every new endpoint via `require_roles([...])` or `get_current_user` and verify `HTTP 403` behavior in `tests/`.
- **Offline Testability**: Unit and E2E tests must run cleanly without external network calls or PyTorch dependencies.
