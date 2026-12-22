"""Tests unitaires & API d'authentification JWT et de contrôle RBAC strict (ENF-01, ENF-02)."""

from datetime import timedelta

from fastapi.testclient import TestClient

from app.core.config import settings
from app.core.security import create_access_token
from app.models.entities import UserRole
from app.routers import auth as auth_router


def test_login_success_and_invalid_credentials(client: TestClient) -> None:
    ok = client.post(
        "/api/v1/auth/login",
        data={"username": "analyst@documind.ai", "password": "AnalystDocuMind2026!"},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["token_type"] == "bearer"
    assert body["role"] == "ANALYST"
    assert len(body["access_token"]) > 30

    bad = client.post(
        "/api/v1/auth/login",
        data={"username": "analyst@documind.ai", "password": "WrongPassword!"},
    )
    assert bad.status_code == 401


def test_expired_and_malformed_jwt_rejected(client: TestClient) -> None:
    expired_token = create_access_token(
        subject="00000000-0000-0000-0000-000000000001",
        role=UserRole.ANALYST,
        expires_delta=timedelta(minutes=-5),
    )
    resp_exp = client.get(
        "/api/v1/documents",
        headers={"Authorization": f"Bearer {expired_token}"},
    )
    assert resp_exp.status_code == 401

    resp_bad = client.get(
        "/api/v1/documents",
        headers={"Authorization": "Bearer malformed.jwt.token"},
    )
    assert resp_bad.status_code == 401


def test_rbac_auditor_forbidden_on_upload_validate_and_admin(
    client: TestClient, auditor_headers: dict[str, str]
) -> None:
    # Lecture autorisée pour AUDITOR
    read_resp = client.get("/api/v1/documents", headers=auditor_headers)
    assert read_resp.status_code == 200

    kpi_resp = client.get("/api/v1/analytics/kpis", headers=auditor_headers)
    assert kpi_resp.status_code == 200

    # Écriture / Upload strictement interdit (HTTP 403)
    up_resp = client.post(
        "/api/v1/documents/upload",
        headers=auditor_headers,
        files={"file": ("facture.pdf", b"%PDF-1.4 dummy", "application/pdf")},
    )
    assert up_resp.status_code == 403

    # Validation HITL strictement interdite (HTTP 403)
    val_resp = client.patch(
        "/api/v1/documents/00000000-0000-0000-0000-000000000001/validate",
        headers=auditor_headers,
        json={
            "validated_data": {},
            "resolved_anomaly_ids": [],
            "decision": "VALIDATED",
        },
    )
    assert val_resp.status_code == 403

    # Routes /admin interdites aux non-ADMIN
    adm_resp = client.get("/api/v1/admin/users", headers=auditor_headers)
    assert adm_resp.status_code == 403


def test_admin_can_manage_users_and_stp_threshold(
    client: TestClient, admin_headers: dict[str, str]
) -> None:
    create_resp = client.post(
        "/api/v1/admin/users",
        headers=admin_headers,
        json={
            "email": "new.analyst@documind.ai",
            "password": "StrongPassword2026!",
            "full_name": "Nouvel Analyste",
            "role": "ANALYST",
        },
    )
    assert create_resp.status_code == 201
    assert create_resp.json()["email"] == "new.analyst@documind.ai"

    thresh_resp = client.patch(
        "/api/v1/admin/stp-threshold",
        headers=admin_headers,
        json={"stp_threshold": 0.88},
    )
    assert thresh_resp.status_code == 200
    assert thresh_resp.json()["stp_threshold"] == 0.88


def test_login_rate_limit(client: TestClient) -> None:
    auth_router._login_attempts.clear()
    previous_limit = settings.login_rate_limit_per_minute
    settings.login_rate_limit_per_minute = 2
    try:
        for _ in range(2):
            response = client.post(
                "/api/v1/auth/login",
                data={"username": "analyst@documind.ai", "password": "wrong"},
            )
            assert response.status_code == 401

        limited = client.post(
            "/api/v1/auth/login",
            data={"username": "analyst@documind.ai", "password": "wrong"},
        )
        assert limited.status_code == 429
    finally:
        settings.login_rate_limit_per_minute = previous_limit
        auth_router._login_attempts.clear()
