"""Tests unitaires et E2E : Fraude ML Multi-Features, Additivité SHAP exacte, Forensique PDF/ELA & Dossier 360°."""

from pathlib import Path

from fastapi.testclient import TestClient

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

from ai_pipeline import analyze_document_forensics, render_ela_heatmap_png_bytes
from app.models.entities import Severity
from app.services.anomaly_ml import FraudMLDetector
from tests.helpers import build_valid_iban, render_pdf_lines


def _wrap_fields(d: dict) -> dict:
    return {
        k: {"value": v, "confidence": 0.96, "source_quote": str(v)}
        for k, v in d.items()
    }


def test_exact_shap_additivity_and_fraud_ml_scoring() -> None:
    detector = FraudMLDetector(db=None)

    # 1. Vérification des performances hors-échantillon du modèle hybride (train/test split sans data leakage)
    metrics = detector.engine.validation_metrics
    assert metrics["roc_auc"] >= 0.90
    assert metrics["f1_score"] >= 0.85

    # 2. Facture nominale saine -> risque faible, aucune alerte, additivité exacte de Shapley
    clean_invoice = _wrap_fields(
        {
            "invoice_number": "FAC-CLEAN-01",
            "issue_date": "2026-12-01",
            "due_date": "2026-12-31",
            "vendor_name": "ATLAS LOGISTIQUE SARL",
            "vendor_tax_id": "001548792000045",
            "po_reference": "PO-2026-0142",
            "amount_ttc": "14400.00",
        }
    )
    clean_invoice["line_items"] = [
        {
            "description": "Transport national",
            "quantity": "2.00",
            "unit_price_ht": "6000.00",
            "line_total_ht": "12000.00",
        }
    ]
    clean_analysis, clean_finding = detector.evaluate_and_explain(
        doc_type="FACTURE",
        extracted_data=clean_invoice,
        s_ocr=0.96,
        s_llm=0.95,
        forensic_report={"tamper_score": 0.04},
        iban_novelty_flag=0.0,
        vendor_median_ttc=14400.0,
    )
    assert clean_finding is None
    assert clean_analysis["fraud_risk_score"] < 0.25
    assert clean_analysis["risk_level"] == "LOW"
    shap_sum_clean = clean_analysis["base_value"] + sum(
        c["shap_value"] for c in clean_analysis["shap_contributions"]
    )
    assert abs(shap_sum_clean - clean_analysis["fraud_risk_score"]) < 1e-3

    # 3. Facture frauduleuse (BEC changement de RIB + échéance urgente 2 jours + PDF falsifié) -> risque CRITICAL
    fraud_invoice = _wrap_fields(
        {
            "invoice_number": "FAC-BEC-999",
            "issue_date": "2026-12-10",
            "due_date": "2026-12-11",
            "vendor_name": "ATLAS LOGISTIQUE SARL",
            "vendor_tax_id": None,
            "po_reference": None,
            "amount_ttc": "45000.00",
        }
    )
    fraud_analysis, fraud_finding = detector.evaluate_and_explain(
        doc_type="FACTURE",
        extracted_data=fraud_invoice,
        s_ocr=0.82,
        s_llm=0.80,
        forensic_report={"tamper_score": 0.84},
        iban_novelty_flag=1.0,
        invoice_count_last_7d=4,
        vendor_median_ttc=14400.0,
    )
    assert fraud_finding is not None
    assert fraud_finding.rule_code == "ML_FRAUD_RISK_HIGH"
    assert fraud_finding.severity == Severity.CRITICAL
    assert fraud_analysis["fraud_risk_score"] >= 0.78
    shap_sum_fraud = fraud_analysis["base_value"] + sum(
        c["shap_value"] for c in fraud_analysis["shap_contributions"]
    )
    assert abs(shap_sum_fraud - fraud_analysis["fraud_risk_score"]) < 1e-3
    positive_features = {
        c["feature"]
        for c in fraud_analysis["shap_contributions"]
        if c["shap_value"] > 0.05
    }
    assert (
        "iban_novelty_flag" in positive_features
        or "forensic_tamper_score" in positive_features
    )


def test_pdf_and_image_ela_forensics_tampering_detection(tmp_path: Path) -> None:
    # 1. PDF authentique généré proprement
    clean_pdf = tmp_path / "clean_doc.pdf"
    render_pdf_lines(
        clean_pdf,
        "FACTURE COMMERCIALE",
        "Document original intègre",
        [
            "Facture N° : FAC-2026-001",
            "Fournisseur : ATLAS LOGISTIQUE SARL",
            "Total HT : 12000.00 MAD",
            "Net à payer TTC : 14400.00 MAD",
        ],
    )
    rep_clean = analyze_document_forensics(clean_pdf)
    assert rep_clean.is_suspicious is False
    assert rep_clean.tamper_score < 0.35

    # 2. PDF falsifié : métadonnées Adobe Photoshop + police/taille discordante sur la même ligne Total TTC
    forged_pdf = tmp_path / "forged_doc.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text(
        (50, 120), "Facture N° : FAC-2026-777", fontsize=11, fontname="helv"
    )
    page.insert_text(
        (50, 150), "Fournisseur : ATLAS LOGISTIQUE SARL", fontsize=11, fontname="helv"
    )
    # Même ordonnée y=200 avec deux familles de polices et tailles différentes (montant falsifié)
    page.insert_text((50, 200), "Net à payer TTC : ", fontsize=11, fontname="helv")
    page.insert_text((165, 200), "98400.00 MAD", fontsize=15, fontname="cour")
    doc.set_metadata(
        {
            "producer": "Adobe Photoshop 25.0",
            "creator": "Canva PDF Editor",
            "creationDate": "D:20261201100000Z",
            "modDate": "D:20261210234500Z",
        }
    )
    doc.save(forged_pdf)
    doc.close()

    rep_forged = analyze_document_forensics(forged_pdf)
    assert rep_forged.is_suspicious is True
    assert rep_forged.tamper_score >= 0.75
    assert len(rep_forged.metadata_flags) >= 2

    heatmap_png = render_ela_heatmap_png_bytes(forged_pdf, page_index=0)
    assert heatmap_png.startswith(b"\x89PNG")


def test_e2e_supplier_360_bec_iban_swap_and_expired_attestation(
    client: TestClient,
    analyst_headers: dict[str, str],
    auditor_headers: dict[str, str],
    tmp_path: Path,
) -> None:
    official_iban = build_valid_iban("MA", "0117800000123456789011")
    attacker_iban = build_valid_iban("MA", "0229900000987654321099")

    # 1. Enregistrement & auto-validation du RIB officiel de ATLAS LOGISTIQUE SARL
    rib_path = tmp_path / "rib_atlas.pdf"
    render_pdf_lines(
        rib_path,
        "RELEVÉ D'IDENTITÉ BANCAIRE (RIB)",
        "Référentiel Bancaire Fournisseur",
        [
            "Titulaire du compte : ATLAS LOGISTIQUE SARL",
            "Banque : Attijariwafa Bank",
            "Domiciliation : Agence Casablanca Entreprises",
            f"IBAN : {official_iban}",
            "BIC / SWIFT : BCMAMAMC",
            "Clé RIB : 45",
            "Devise : MAD",
        ],
    )
    up_rib = client.post(
        "/api/v1/documents/upload",
        headers=analyst_headers,
        files={"file": ("rib_atlas.pdf", rib_path.read_bytes(), "application/pdf")},
    )
    assert up_rib.status_code == 201
    rib_id = up_rib.json()["document_id"]
    proc_rib = client.post(
        f"/api/v1/documents/{rib_id}/process?ocr=tesseract&llm=regex&vlm=false",
        headers=analyst_headers,
    )
    assert proc_rib.status_code == 200
    assert proc_rib.json()["status"] == "AUTO_VALIDATED"

    # 2. Soumission d'une facture avec variante de nom ("ATLAS LOGISTIQUE S.A.R.L.") et FAUX IBAN pirate (Fraude BEC)
    bec_inv_path = tmp_path / "facture_bec_fraud.pdf"
    render_pdf_lines(
        bec_inv_path,
        "FACTURE COMMERCIALE",
        "Test Fraude au Changement de RIB",
        [
            "Facture N° : FAC-2026-9901",
            "Date d'émission : 2026-12-05",
            "Date d'échéance : 2026-12-07",
            "Fournisseur : ATLAS LOGISTIQUE S.A.R.L.",
            "ICE : 001548792000045",
            "Réf. Commande : PO-2026-0142",
            "Total HT : 12000.00 MAD",
            "TVA (20%) : 2400.00 MAD",
            "Net à payer TTC : 14400.00 MAD",
            f"IBAN : {attacker_iban}",
        ],
    )
    up_bec = client.post(
        "/api/v1/documents/upload",
        headers=analyst_headers,
        files={
            "file": (
                "facture_bec_fraud.pdf",
                bec_inv_path.read_bytes(),
                "application/pdf",
            )
        },
    )
    bec_id = up_bec.json()["document_id"]
    proc_bec = client.post(
        f"/api/v1/documents/{bec_id}/process?ocr=tesseract&llm=regex&vlm=false",
        headers=analyst_headers,
    )
    assert proc_bec.status_code == 200
    bec_body = proc_bec.json()
    assert bec_body["status"] == "NEEDS_REVIEW"
    bec_rules = {a["rule_code"] for a in bec_body["anomalies"]}
    assert "IBAN_RIB_MISMATCH" in bec_rules
    assert bec_body["fraud_analysis"] is not None
    assert bec_body["fraud_analysis"]["fraud_risk_score"] > 0.35

    # 3. Soumission d'une Attestation expirée pour MAGHREB TECH SOLUTIONS SA puis d'une facture associée
    att_exp_path = tmp_path / "att_maghreb_exp.pdf"
    render_pdf_lines(
        att_exp_path,
        "ATTESTATION DE RÉGULARITÉ FISCALE",
        "Direction Générale des Impôts",
        [
            "ATTESTATION DE RÉGULARITÉ FISCALE",
            "Certificat N° : DGI-2025-4412",
            "Société : MAGHREB TECH SOLUTIONS SA",
            "ICE : 002398114000089",
            "Autorité émettrice : Direction Générale des Impôts",
            "Date d'émission : 2025-01-10",
            "Valable jusqu'au : 2025-07-10",
        ],
    )
    up_att = client.post(
        "/api/v1/documents/upload",
        headers=analyst_headers,
        files={
            "file": (
                "att_maghreb_exp.pdf",
                att_exp_path.read_bytes(),
                "application/pdf",
            )
        },
    )
    att_id = up_att.json()["document_id"]
    client.post(
        f"/api/v1/documents/{att_id}/process?ocr=tesseract&llm=regex&vlm=false",
        headers=analyst_headers,
    )

    mag_iban = build_valid_iban("MA", "0117800000555566667777")
    mag_inv_path = tmp_path / "facture_maghreb.pdf"
    render_pdf_lines(
        mag_inv_path,
        "FACTURE COMMERCIALE",
        "Facture fournisseur avec attestation expirée en base",
        [
            "Facture N° : FAC-MAG-2026-01",
            "Date d'émission : 2026-12-05",
            "Date d'échéance : 2027-01-05",
            "Fournisseur : MAGHREB TECH SOLUTIONS SA",
            "ICE : 002398114000089",
            "Réf. Commande : PO-2026-0143",
            "Total HT : 30000.00 MAD",
            "TVA (20%) : 6000.00 MAD",
            "Net à payer TTC : 36000.00 MAD",
            f"IBAN : {mag_iban}",
        ],
    )
    up_mag = client.post(
        "/api/v1/documents/upload",
        headers=analyst_headers,
        files={
            "file": (
                "facture_maghreb.pdf",
                mag_inv_path.read_bytes(),
                "application/pdf",
            )
        },
    )
    mag_id = up_mag.json()["document_id"]
    proc_mag = client.post(
        f"/api/v1/documents/{mag_id}/process?ocr=tesseract&llm=regex&vlm=false",
        headers=analyst_headers,
    )
    assert proc_mag.status_code == 200
    mag_rules = {a["rule_code"] for a in proc_mag.json()["anomalies"]}
    assert "SUPPLIER_ATTESTATION_EXPIRED" in mag_rules
    assert proc_mag.json()["status"] == "NEEDS_REVIEW"

    # 4. Vérification des routes REST Dossier Fournisseur 360° & Carte thermique Forensique ELA
    sup_list = client.get("/api/v1/suppliers", headers=auditor_headers)
    assert sup_list.status_code == 200
    suppliers = sup_list.json()
    assert len(suppliers) >= 8

    atlas_dossier_resp = client.get(
        "/api/v1/suppliers/001548792000045/dossier",
        headers=auditor_headers,
    )
    assert atlas_dossier_resp.status_code == 200
    atlas_dossier = atlas_dossier_resp.json()
    assert atlas_dossier["has_validated_rib"] is True
    assert official_iban in atlas_dossier["validated_ibans"]
    assert len(atlas_dossier["documents"]) == 2

    ela_resp = client.get(
        f"/api/v1/documents/{bec_id}/forensics/ela?page=0",
        headers=auditor_headers,
    )
    assert ela_resp.status_code == 200
    assert ela_resp.headers["content-type"] == "image/png"
    assert ela_resp.content.startswith(b"\x89PNG")
