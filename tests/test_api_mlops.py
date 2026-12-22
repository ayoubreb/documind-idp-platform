"""Tests MLOps : Endpoints /, /health, /metrics Prometheus, /api/v1/predict/classify & Quality Gate F1."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from ai_pipeline.classifier import ClassificationResult
from ai_pipeline.train_mlflow import enforce_f1_quality_gate
from app.core.config import Settings


def _make_mock_classifier() -> MagicMock:
    mock_clf = MagicMock()
    mock_clf.model_version = "clf-mock-v3.0"

    def _predict_side_effect(text: str) -> ClassificationResult:
        if "FACTURE" in text.upper():
            return ClassificationResult(
                doc_type="FACTURE",
                confidence=0.94,
                probabilities={
                    "FACTURE": 0.94,
                    "BON_COMMANDE": 0.03,
                    "RIB": 0.02,
                    "ATTESTATION": 0.01,
                },
                model_version="clf-mock-v3.0",
            )
        return ClassificationResult(
            doc_type="AUTRE",
            confidence=0.41,
            probabilities={
                "FACTURE": 0.41,
                "BON_COMMANDE": 0.25,
                "RIB": 0.20,
                "ATTESTATION": 0.14,
            },
            model_version="clf-mock-v3.0",
        )

    mock_clf.predict.side_effect = _predict_side_effect
    return mock_clf


def test_root_and_health_endpoints_with_mocked_model(client: TestClient) -> None:
    mock_clf = _make_mock_classifier()
    with patch.object(main_module, "load_cached_classifier", return_value=mock_clf):
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert root_resp.json()["status"] == "UP"

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        body = health_resp.json()
        assert body["status"] == "UP"
        assert body["model_loaded"] is True
        assert body["model_version"] == "clf-mock-v3.0"


def test_predict_classify_and_prometheus_metrics(client: TestClient) -> None:
    mock_clf = _make_mock_classifier()
    with patch.object(main_module, "load_cached_classifier", return_value=mock_clf):
        # 1. Cas nominal haute confiance -> routage STP
        resp_stp = client.post(
            "/api/v1/predict/classify",
            json={
                "text": "FACTURE COMMERCIALE N° FAC-2026-009 Total HT 10000 MAD TVA 20% TTC 12000 MAD",
                "vendor_ice": "001548792000045",
            },
        )
        assert resp_stp.status_code == 200
        data_stp = resp_stp.json()
        assert data_stp["classe"] == "FACTURE"
        assert data_stp["confidence"] == 0.94
        assert data_stp["stp_decision"] == "STP"
        assert data_stp["vendor_ice"] == "001548792000045"

        # 2. Cas hors-distribution / faible confiance -> routage HITL
        resp_hitl = client.post(
            "/api/v1/predict/classify",
            json={"text": "Courrier divers d'information générale administrative"},
        )
        assert resp_hitl.status_code == 200
        data_hitl = resp_hitl.json()
        assert data_hitl["classe"] == "AUTRE"
        assert data_hitl["stp_decision"] == "HITL"

        # 3. Vérification de l'exposition Prometheus GET /metrics
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics_text = metrics_resp.text
        assert 'documind_predictions_total{classe="FACTURE"}' in metrics_text
        assert 'documind_predictions_total{classe="AUTRE"}' in metrics_text
        assert 'documind_stp_routing_total{decision="STP"}' in metrics_text
        assert 'documind_stp_routing_total{decision="HITL"}' in metrics_text


def test_predict_classify_invalid_payload_returns_422(client: TestClient) -> None:
    resp_short = client.post("/api/v1/predict/classify", json={"text": "a"})
    assert resp_short.status_code == 422

    resp_missing = client.post("/api/v1/predict/classify", json={})
    assert resp_missing.status_code == 422

    resp_extra = client.post(
        "/api/v1/predict/classify",
        json={"text": "FACTURE N° 12345", "champ_inconnu": True},
    )
    assert resp_extra.status_code == 422


def test_sqlite_fallback_and_mlflow_quality_gate() -> None:
    cfg = Settings(_env_file=None, database_url="")
    assert cfg.database_url.startswith("sqlite:///")

    enforce_f1_quality_gate(0.91, min_f1_threshold=0.85)
    with pytest.raises(ValueError, match="Model validation failed"):
        enforce_f1_quality_gate(0.74, min_f1_threshold=0.85)
