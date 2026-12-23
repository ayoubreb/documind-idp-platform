"""Fixtures pytest partagées : base SQLite isolée en mémoire, seeding RBAC/PO et TestClient FastAPI."""

import sys
from collections.abc import Generator
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = REPO_ROOT / "backend"
for p in (str(REPO_ROOT), str(BACKEND_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import Session, sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from ai_pipeline.classifier import set_default_classifier  # noqa: E402
from app.core.config import settings  # noqa: E402
from app.core.database import Base, get_db  # noqa: E402
from app.core.seed import seed_database  # noqa: E402
from app.main import app  # noqa: E402
from app.routers import auth as auth_router  # noqa: E402


@pytest.fixture(autouse=True)
def reset_login_rate_limiter() -> Generator[None, None, None]:
    """Réinitialise le compteur du rate limiter /api/v1/auth/login avant chaque test."""
    auth_router._login_attempts.clear()
    yield
    auth_router._login_attempts.clear()


@pytest.fixture()
def db_session(tmp_path: Path) -> Generator[Session, None, None]:
    settings.auto_seed_on_startup = False
    settings.upload_dir = str(tmp_path / "uploads")
    settings.model_dir = str(tmp_path / "models_registry")
    settings.embedding_backend = "tfidf_svd"
    settings.stp_threshold = 0.85

    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(
        bind=test_engine, autocommit=False, autoflush=False, class_=Session
    )
    Base.metadata.create_all(bind=test_engine)

    with TestingSessionLocal() as session:
        seed_database(session)
        yield session

    set_default_classifier(None)
    Base.metadata.drop_all(bind=test_engine)


@pytest.fixture()
def client(db_session: Session) -> Generator[TestClient, None, None]:
    def _override_get_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def login_headers(client: TestClient, email: str, password: str) -> dict[str, str]:
    resp = client.post(
        "/api/v1/auth/login",
        data={"username": email, "password": password},
    )
    assert resp.status_code == 200, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def admin_headers(client: TestClient) -> dict[str, str]:
    return login_headers(client, "admin@documind.ai", "AdminDocuMind2026!")


@pytest.fixture()
def analyst_headers(client: TestClient) -> dict[str, str]:
    return login_headers(client, "analyst@documind.ai", "AnalystDocuMind2026!")


@pytest.fixture()
def auditor_headers(client: TestClient) -> dict[str, str]:
    return login_headers(client, "auditor@documind.ai", "AuditorDocuMind2026!")


@pytest.fixture()
def n8n_headers(client: TestClient) -> dict[str, str]:
    return login_headers(client, "n8n@documind.ai", "N8nServiceDocuMind2026!")
