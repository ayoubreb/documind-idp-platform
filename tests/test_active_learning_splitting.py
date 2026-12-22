"""Tests unitaires et E2E du 3e Chantier IA/ML : Classifieur Hybride, Document Splitting, Active Learning Few-Shot & Conformal STP."""

from pathlib import Path

from fastapi.testclient import TestClient

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

from ai_pipeline import DocumentClassifier
from tests.helpers import build_valid_iban, render_pdf_lines


def test_hybrid_classifier_ocr_noise_and_stratified_cv_persistence(
    tmp_path: Path,
) -> None:
    clf = DocumentClassifier()
    clf.ensure_fitted()

    assert clf.last_report is not None
    assert clf.last_report.cv_f1_macro >= 0.90
    assert len(clf.last_report.confusion_matrix) == 4

    # Robustesse aux corruptions OCR grâce à la branche sous-mots char_wb (3-5 grammes)
    noisy_invoice = "F4CTURE C0MMERCIALE N° FAC-2026-88 M0ntant H0rs Taxes TVA 20% Net a payer TTC IBAN"
    noisy_rib = "R3LEVE D'1DENTITE BANCA1RE RIB Titulaire Domiciliation Code Guichet Clé RIB IBAN BIC SWIFT"
    assert clf.predict(noisy_invoice).doc_type == "FACTURE"
    assert clf.predict(noisy_rib).doc_type == "RIB"

    model_file = tmp_path / "registry" / "clf.pkl"
    clf.save(model_file)
    assert model_file.exists() and model_file.with_suffix(".json").exists()

    reloaded = DocumentClassifier().load(model_file)
    assert reloaded.model_version == clf.model_version
    assert reloaded.predict(noisy_invoice).doc_type == "FACTURE"


def test_e2e_multipage_pdf_bundle_splitting_and_ingestion(
    client: TestClient,
    analyst_headers: dict[str, str],
    tmp_path: Path,
) -> None:
    iban = build_valid_iban("MA", "0117800000123456789077")

    # Créer 3 PDF distincts puis les fusionner en une seule liasse multi-documents de 3 pages
    p1 = tmp_path / "p1_inv.pdf"
    p2 = tmp_path / "p2_rib.pdf"
    p3 = tmp_path / "p3_att.pdf"

    render_pdf_lines(
        p1,
        "FACTURE COMMERCIALE",
        "Page 1 de la liasse",
        [
            "Facture N° : FAC-BUNDLE-01",
            "Date d'émission : 2026-12-01",
            "Date d'échéance : 2026-12-31",
            "Fournisseur : ATLAS LOGISTIQUE SARL",
            "ICE : 001548792000045",
            "Réf. Commande : PO-2026-0142",
            "Total HT : 12000.00 MAD",
            "TVA (20%) : 2400.00 MAD",
            "Net à payer TTC : 14400.00 MAD",
            f"IBAN : {iban}",
        ],
    )
    render_pdf_lines(
        p2,
        "RELEVÉ D'IDENTITÉ BANCAIRE",
        "Page 2 de la liasse",
        [
            "RELEVÉ D'IDENTITÉ BANCAIRE RIB",
            "Titulaire du compte : ATLAS LOGISTIQUE SARL",
            "Banque : Attijariwafa Bank",
            "Domiciliation : Casablanca",
            f"IBAN : {iban}",
            "BIC : BCMAMAMC",
            "Clé RIB : 45",
            "Devise : MAD",
        ],
    )
    render_pdf_lines(
        p3,
        "ATTESTATION DE RÉGULARITÉ FISCALE",
        "Page 3 de la liasse",
        [
            "ATTESTATION DE RÉGULARITÉ FISCALE",
            "Certificat N° : DGI-2026-7788",
            "Société : ATLAS LOGISTIQUE SARL",
            "ICE : 001548792000045",
            "Autorité émettrice : Direction Générale des Impôts",
            "Date d'émission : 2026-10-01",
            "Valable jusqu'au : 2027-10-01",
        ],
    )

    bundle_doc = fitz.open()
    for part in (p1, p2, p3):
        with fitz.open(part) as sub:
            bundle_doc.insert_pdf(sub)
    bundle_path = tmp_path / "liasse_fournisseur_complete.pdf"
    bundle_doc.save(bundle_path)
    bundle_doc.close()

    resp = client.post(
        "/api/v1/documents/split-upload?auto_process=true&ocr=tesseract&llm=regex&vlm=false",
        headers=analyst_headers,
        files={
            "file": (
                "liasse_fournisseur_complete.pdf",
                bundle_path.read_bytes(),
                "application/pdf",
            )
        },
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["total_segments"] == 3
    detected_types = [seg["predicted_doc_type"] for seg in body["segments"]]
    assert detected_types == ["FACTURE", "RIB", "ATTESTATION"]


def test_e2e_hitl_active_learning_few_shot_retraining_and_conformal_stp(
    client: TestClient,
    analyst_headers: dict[str, str],
    auditor_headers: dict[str, str],
    tmp_path: Path,
) -> None:
    iban = build_valid_iban("MA", "0117800000123456789088")

    # 1. Première facture ATLAS LOGISTIQUE validée et corrigée en HITL (capitalise la mémoire fournisseur)
    inv1_path = tmp_path / "inv_al_1.pdf"
    render_pdf_lines(
        inv1_path,
        "FACTURE COMMERCIALE",
        "Facture initiale HITL",
        [
            "Facture N° : FAC-AL-001",
            "Date d'émission : 2026-12-01",
            "Date d'échéance : 2026-12-31",
            "Fournisseur : ATLAS LOGISTIQUE",
            "ICE : 001548792000045",
            "Réf. Commande : PO-2026-0142",
            "Total HT : 12000.00",
            "TVA (20%) : 2400.00",
            "Net à payer TTC : 14800.00",
            f"IBAN : {iban}",
        ],
    )
    up1 = client.post(
        "/api/v1/documents/upload",
        headers=analyst_headers,
        files={"file": ("inv_al_1.pdf", inv1_path.read_bytes(), "application/pdf")},
    )
    doc1_id = up1.json()["document_id"]
    proc1 = client.post(
        f"/api/v1/documents/{doc1_id}/process?ocr=tesseract&llm=regex&vlm=false",
        headers=analyst_headers,
    )
    assert proc1.status_code == 200
    body1 = proc1.json()
    assert body1["status"] == "NEEDS_REVIEW"

    # L'analyste corrige le nom légal complet, ajoute la devise "MAD" et corrige le TTC en HITL
    validated_payload = dict(body1["extracted_data"])
    validated_payload["vendor_name"] = {
        "value": "ATLAS LOGISTIQUE SARL",
        "confidence": 1.0,
        "source_quote": "Correction HITL",
    }
    validated_payload["currency"] = {
        "value": "MAD",
        "confidence": 1.0,
        "source_quote": "Correction HITL",
    }
    validated_payload["amount_ttc"] = {
        "value": "14400.00",
        "confidence": 1.0,
        "source_quote": "Correction HITL",
    }
    anom_ids = [a["id"] for a in body1["anomalies"] if a.get("id")]
    val_resp = client.patch(
        f"/api/v1/documents/{doc1_id}/validate",
        headers=analyst_headers,
        json={
            "validated_data": validated_payload,
            "resolved_anomaly_ids": anom_ids,
            "decision": "VALIDATED",
            "corrected_doc_type": "FACTURE",
        },
    )
    assert val_resp.status_code == 200

    # 2. Deuxième facture du même fournisseur (même ICE, devise omise sur le document) -> profite du Few-Shot & mémoire fournisseur
    inv2_path = tmp_path / "inv_al_2.pdf"
    render_pdf_lines(
        inv2_path,
        "FACTURE COMMERCIALE",
        "Facture suivante bénéficiant de l'Active Learning",
        [
            "Facture N° : FAC-AL-002",
            "Date d'émission : 2026-12-03",
            "Date d'échéance : 2027-01-02",
            "Fournisseur : ATLAS LOGISTIQUE",
            "ICE : 001548792000045",
            "Réf. Commande : PO-2026-0142",
            "Total HT : 12000.00",
            "TVA (20%) : 2400.00",
            "Net à payer TTC : 14400.00",
            f"IBAN : {iban}",
        ],
    )
    up2 = client.post(
        "/api/v1/documents/upload",
        headers=analyst_headers,
        files={"file": ("inv_al_2.pdf", inv2_path.read_bytes(), "application/pdf")},
    )
    doc2_id = up2.json()["document_id"]
    proc2 = client.post(
        f"/api/v1/documents/{doc2_id}/process?ocr=tesseract&llm=regex&vlm=false",
        headers=analyst_headers,
    )
    assert proc2.status_code == 200
    body2 = proc2.json()
    assert body2["extracted_data"]["vendor_name"]["value"] == "ATLAS LOGISTIQUE SARL"
    assert body2["extracted_data"]["currency"]["value"] == "MAD"

    al_meta = body2["fraud_analysis"]["active_learning"]
    assert al_meta["few_shot_examples_used"] >= 1
    assert al_meta["matched_vendor_memory"] == "ATLAS LOGISTIQUE SARL"
    assert "currency" in al_meta["applied_memory_hints"]
    assert "conformal_stp" in al_meta
    assert 0.0 <= al_meta["conformal_stp"]["calibrated_stp_prob"] <= 1.0

    # 3. Contrôle RBAC & Ré-entraînement supervisé explicite via /api/v1/mlops/retrain
    forbid_retrain = client.post("/api/v1/mlops/retrain", headers=auditor_headers)
    assert forbid_retrain.status_code == 403

    retrain_resp = client.post("/api/v1/mlops/retrain", headers=analyst_headers)
    assert retrain_resp.status_code == 200, retrain_resp.text
    ret_body = retrain_resp.json()
    assert ret_body["classifier_report"]["model_version"] == "clf-hitl-v2.1"
    assert ret_body["classifier_report"]["hitl_samples"] >= 1
    assert ret_body["classifier_report"]["cv_f1_macro"] >= 0.90
    assert ret_body["stp_calibrator_report"]["roc_auc"] >= 0.85

    # 4. Vérification de l'observabilité MLOps (exactitude champ par champ + drift monitoring)
    mlops_status = client.get("/api/v1/mlops/status", headers=auditor_headers)
    assert mlops_status.status_code == 200
    st_body = mlops_status.json()
    assert st_body["hitl_validated_documents"] >= 1
    assert "amount_ttc" in st_body["field_accuracy_hitl"]
    assert st_body["drift_monitoring"]["drift_detected"] is False
