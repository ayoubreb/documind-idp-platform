"""Tests unitaires et E2E du Chantier 4 (+ vérifications Chantier 3) : Embeddings 256d, R2b SEMANTIC_DUPLICATE & RAG Hybride."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from ai_pipeline import (
    EMBEDDING_DIM,
    DeterministicTfidfSvdEmbedder,
    GeminiEmbeddingProvider,
    OllamaEmbeddingProvider,
    ResilientEmbeddingService,
    cosine_similarity_vec,
)
from app.services.active_learning import STPMetaCalibrator
from tests.helpers import build_valid_iban, render_pdf_lines


def test_chantier3_sample_weight_no_duplication_and_20_hitl_threshold_guard() -> None:
    cal = STPMetaCalibrator(alpha=0.10)

    # Sous 20 dossiers HITL (ex: 6 observations), le seuil heuristique 0.85 est strictement préservé
    small_x = [[0.94, 0.92, 0.93, 1.0, 0.95, 0.88, 0.95] for _ in range(3)] + [
        [0.60, 0.65, 0.55, 0.50, 0.60, 0.45, 0.50] for _ in range(3)
    ]
    small_y = [1, 1, 1, 0, 0, 0]
    m_small = cal.fit_with_conformal_calibration(hitl_x=small_x, hitl_y=small_y)
    assert m_small["hitl_observations_used"] == 6
    assert m_small["recommended_stp_threshold"] == 0.85
    assert "heuristic_fallback" in m_small["threshold_policy"]

    # Entre 20 et 59 dossiers HITL -> mode shadow (calcule et logge sans remplacer 0.85)
    shadow_x = [[0.95, 0.94, 0.94, 1.0, 0.96, 0.90, 0.96] for _ in range(12)] + [
        [0.58, 0.62, 0.52, 0.45, 0.55, 0.40, 0.45] for _ in range(12)
    ]
    shadow_y = [1] * 12 + [0] * 12
    m_shadow = cal.fit_with_conformal_calibration(hitl_x=shadow_x, hitl_y=shadow_y)
    assert m_shadow["hitl_observations_used"] == 24
    assert m_shadow["deployment_mode"] == "shadow"
    assert m_shadow["recommended_stp_threshold"] == 0.85
    assert "shadow_mode" in m_shadow["threshold_policy"]

    # À partir de 60 dossiers HITL ET >= 10 exceptions, le mode actif prend le relais
    large_x = [[0.95, 0.94, 0.94, 1.0, 0.96, 0.90, 0.96] for _ in range(48)] + [
        [0.58, 0.62, 0.52, 0.45, 0.55, 0.40, 0.45] for _ in range(12)
    ]
    large_y = [1] * 48 + [0] * 12
    m_large = cal.fit_with_conformal_calibration(hitl_x=large_x, hitl_y=large_y)
    assert m_large["hitl_observations_used"] == 60
    assert m_large["deployment_mode"] == "active"
    assert "conformal_calibrated" in m_large["threshold_policy"]
    assert 0.78 <= m_large["recommended_stp_threshold"] <= 0.95


def test_embedding_providers_gemini_ollama_and_offline_svd_fallback() -> None:
    offline = DeterministicTfidfSvdEmbedder()
    vecs = offline.embed_texts(
        [
            "Facture FAC-2026-0891 Fournisseur ATLAS LOGISTIQUE SARL Total TTC 14400.00 MAD Transport routier",
            "Facture FAC-2026-O89I Fournisseur ATLAS LOGISTIQUE SARL Total TTC 14400.00 MAD Transport routier",
            "ATTESTATION DE VIGILANCE CNSS Certificat social valide jusqu'au 2027-09-01",
        ]
    )
    assert len(vecs) == 3
    assert all(len(v) == EMBEDDING_DIM for v in vecs)
    assert abs(float(np.linalg.norm(vecs[0])) - 1.0) < 1e-3

    sim_near_dup = cosine_similarity_vec(vecs[0], vecs[1])
    sim_unrelated = cosine_similarity_vec(vecs[0], vecs[2])
    assert sim_near_dup >= 0.94
    assert sim_unrelated < 0.75

    class _FakeResp:
        def __init__(self, payload: dict, status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> dict:
            return self._payload

    with patch(
        "httpx.Client.post",
        return_value=_FakeResp({"embeddings": [{"values": [0.5] * 256}]}),
    ):
        gem = GeminiEmbeddingProvider(api_key="fake-key")
        g_vec = gem.embed_query("facture transport")
        assert len(g_vec) == EMBEDDING_DIM
        assert abs(float(np.linalg.norm(g_vec)) - 1.0) < 1e-3

    with patch(
        "httpx.Client.post",
        return_value=_FakeResp({"embeddings": [[0.25] * 768]}),
    ):
        oll = OllamaEmbeddingProvider(model="nomic-embed-text")
        o_vec = oll.embed_query("facture cloud")
        assert len(o_vec) == EMBEDDING_DIM
        assert abs(float(np.linalg.norm(o_vec)) - 1.0) < 1e-3

    # Repli transparent hors-ligne si Ollama est injoignable
    with patch("httpx.Client.post", side_effect=RuntimeError("offline")):
        svc = ResilientEmbeddingService(backend="ollama", allow_offline_fallback=True)
        fb_vec, fb_model = svc.embed_query("test repli svd")
        assert len(fb_vec) == EMBEDDING_DIM
        assert fb_model == "offline:tfidf-svd-256"


def test_e2e_r2b_semantic_duplicate_catches_rescan_without_blocking_monthly_recurring(
    client: TestClient,
    analyst_headers: dict[str, str],
    tmp_path: Path,
) -> None:
    iban = build_valid_iban("MA", "0117800000123456789033")

    def _build_inv(path: Path, inv_no: str, iss_date: str, due_date: str) -> bytes:
        render_pdf_lines(
            path,
            "FACTURE COMMERCIALE",
            "Abonnement logistique mensuel DocuMind",
            [
                f"Facture N° : {inv_no}",
                f"Date d'émission : {iss_date}",
                f"Date d'échéance : {due_date}",
                "Fournisseur : ATLAS LOGISTIQUE SARL",
                "ICE : 001548792000045",
                "Réf. Commande : PO-2026-0142",
                "Désignation | Qté | PU HT | Total HT",
                "1. Transport routier | Qté: 2 | PU HT: 6000.00 | Total HT: 12000.00",
                "Total HT : 12000.00 MAD",
                "TVA (20%) : 2400.00 MAD",
                "Net à payer TTC : 14400.00 MAD",
                f"IBAN : {iban}",
            ],
        )
        return path.read_bytes()

    # 1. Facture mensuelle de Novembre (FAC-2026-1101) -> AUTO_VALIDATED
    nov_bytes = _build_inv(
        tmp_path / "nov.pdf", "FAC-2026-1101", "2026-11-02", "2026-12-02"
    )
    up_nov = client.post(
        "/api/v1/documents/upload",
        headers=analyst_headers,
        files={"file": ("nov.pdf", nov_bytes, "application/pdf")},
    )
    nov_id = up_nov.json()["document_id"]
    proc_nov = client.post(
        f"/api/v1/documents/{nov_id}/process?ocr=tesseract&llm=regex&vlm=false",
        headers=analyst_headers,
    )
    assert proc_nov.status_code == 200
    assert proc_nov.json()["status"] == "AUTO_VALIDATED", proc_nov.json()

    # 2. Facture mensuelle récurrente légitime de Décembre (même montant 14400 MAD, même texte, 33 jours plus tard, n° FAC-2026-1201)
    # -> NE DOIT PAS déclencher SEMANTIC_DUPLICATE !
    dec_bytes = _build_inv(
        tmp_path / "dec.pdf", "FAC-2026-1201", "2026-12-05", "2027-01-05"
    )
    up_dec = client.post(
        "/api/v1/documents/upload",
        headers=analyst_headers,
        files={"file": ("dec.pdf", dec_bytes, "application/pdf")},
    )
    dec_id = up_dec.json()["document_id"]
    proc_dec = client.post(
        f"/api/v1/documents/{dec_id}/process?ocr=tesseract&llm=regex&vlm=false",
        headers=analyst_headers,
    )
    assert proc_dec.status_code == 200
    dec_rules = {a["rule_code"] for a in proc_dec.json()["anomalies"]}
    assert "SEMANTIC_DUPLICATE" not in dec_rules

    # 3. Re-scan bruité de la même facture de Décembre (n° altéré par bruit OCR "FAC-2026-1281" != "FAC-2026-1201", échappe à R2 exact)
    # -> DOIT déclencher R2b SEMANTIC_DUPLICATE (cosinus >= 0.94 + TTC identique + RapidFuzz >= 88%) !
    dup_scan_bytes = _build_inv(
        tmp_path / "dec_rescan.pdf", "FAC-2026-1281", "2026-12-05", "2027-01-05"
    )
    up_dup = client.post(
        "/api/v1/documents/upload",
        headers=analyst_headers,
        files={"file": ("dec_rescan.pdf", dup_scan_bytes, "application/pdf")},
    )
    dup_id = up_dup.json()["document_id"]
    proc_dup = client.post(
        f"/api/v1/documents/{dup_id}/process?ocr=tesseract&llm=regex&vlm=false",
        headers=analyst_headers,
    )
    assert proc_dup.status_code == 200
    dup_body = proc_dup.json()
    dup_rules = {a["rule_code"] for a in dup_body["anomalies"]}
    assert "DUPLICATE_INVOICE" not in dup_rules
    assert "SEMANTIC_DUPLICATE" in dup_rules
    assert dup_body["status"] == "NEEDS_REVIEW"


def test_e2e_hybrid_rag_auditor_query_citations_and_strict_rbac(
    client: TestClient,
    admin_headers: dict[str, str],
    analyst_headers: dict[str, str],
    auditor_headers: dict[str, str],
    n8n_headers: dict[str, str],
    tmp_path: Path,
) -> None:
    iban_atlas = build_valid_iban("MA", "0117800000123456789041")
    iban_zenith = build_valid_iban("MA", "0117800000123456789042")

    # Dossier 1 : ATLAS LOGISTIQUE conforme (14400 MAD - Transport routier)
    p_atlas = tmp_path / "rag_atlas.pdf"
    render_pdf_lines(
        p_atlas,
        "FACTURE COMMERCIALE",
        "Corpus RAG DocuMind",
        [
            "Facture N° : FAC-RAG-101",
            "Date d'émission : 2026-12-02",
            "Date d'échéance : 2027-01-02",
            "Fournisseur : ATLAS LOGISTIQUE SARL",
            "ICE : 001548792000045",
            "Réf. Commande : PO-2026-0142",
            "1. Transport routier frigorifique | Qté: 2 | PU HT: 6000.00 | Total HT: 12000.00",
            "Total HT : 12000.00 MAD",
            "TVA (20%) : 2400.00 MAD",
            "Net à payer TTC : 14400.00 MAD",
            f"IBAN : {iban_atlas}",
        ],
    )
    id_atlas = client.post(
        "/api/v1/documents/upload",
        headers=analyst_headers,
        files={"file": ("rag_atlas.pdf", p_atlas.read_bytes(), "application/pdf")},
    ).json()["document_id"]
    client.post(
        f"/api/v1/documents/{id_atlas}/process?ocr=tesseract&llm=regex&vlm=false",
        headers=analyst_headers,
    )

    # Dossier 2 : ZENITH CLOUD INFRA avec anomalie TVA (61500 MAD - Serveurs GPU dédiés)
    p_zenith = tmp_path / "rag_zenith.pdf"
    render_pdf_lines(
        p_zenith,
        "FACTURE COMMERCIALE",
        "Corpus RAG DocuMind",
        [
            "Facture N° : FAC-RAG-202",
            "Date d'émission : 2026-12-04",
            "Date d'échéance : 2027-01-04",
            "Fournisseur : ZENITH CLOUD INFRA SARL",
            "ICE : 002871234000067",
            "Réf. Commande : PO-2026-0146",
            "1. Serveurs GPU Kubernetes | Qté: 1 | PU HT: 50000.00 | Total HT: 50000.00",
            "Total HT : 50000.00 MAD",
            "TVA (20%) : 10000.00 MAD",
            "Net à payer TTC : 61500.00 MAD",
            f"IBAN : {iban_zenith}",
        ],
    )
    id_zenith = client.post(
        "/api/v1/documents/upload",
        headers=analyst_headers,
        files={"file": ("rag_zenith.pdf", p_zenith.read_bytes(), "application/pdf")},
    ).json()["document_id"]
    client.post(
        f"/api/v1/documents/{id_zenith}/process?ocr=tesseract&llm=regex&vlm=false",
        headers=analyst_headers,
    )

    # 1. Contrôle strict RBAC : SERVICE_N8N interdit sur /rag/query (403), AUDITOR autorisé sur /rag/query (200) mais interdit sur /rag/reindex (403)
    forbid_n8n = client.post(
        "/api/v1/rag/query",
        headers=n8n_headers,
        json={"query": "Quelles factures cloud ?"},
    )
    assert forbid_n8n.status_code == 403

    forbid_auditor_reindex = client.post("/api/v1/rag/reindex", headers=auditor_headers)
    assert forbid_auditor_reindex.status_code == 403

    ok_admin = client.post(
        "/api/v1/rag/query",
        headers=admin_headers,
        json={"query": "Transport routier frigorifique"},
    )
    assert ok_admin.status_code == 200

    # 2. Requête RAG Hybride par l'AUDITOR (filtre SQL has_anomaly=True + min_amount_ttc=30000 + recherche sémantique GPU/Kubernetes)
    rag_resp = client.post(
        "/api/v1/rag/query",
        headers=auditor_headers,
        json={
            "query": "Quelles factures concernent les serveurs GPU dédiés Kubernetes avec anomalie ?",
            "has_anomaly": True,
            "min_amount_ttc": "30000.00",
            "top_k": 3,
        },
    )
    assert rag_resp.status_code == 200, rag_resp.text
    rag_body = rag_resp.json()
    assert rag_body["matched_documents_count"] == 1
    assert len(rag_body["citations"]) == 1

    cit = rag_body["citations"][0]
    assert cit["document_id"] == id_zenith
    assert cit["filename"] == "rag_zenith.pdf"
    assert "TVA_MISMATCH" in cit["anomalies"]
    assert len(cit["exact_excerpt"]) > 10
    assert f"Validation_HITL?doc_id={id_zenith}" in cit["review_url"]
    assert "rag_zenith.pdf" in rag_body["answer"] or "Source 1" in rag_body["answer"]
