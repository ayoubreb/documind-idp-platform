"""Tests d'intégration de bout en bout (E2E) : STP, anti-doublon SHA-256, HITL, Audit JSONB & KPIs."""

from pathlib import Path

from fastapi.testclient import TestClient

from tests.helpers import build_valid_iban, render_pdf_lines


def _make_invoice_pdf(
    target: Path,
    inv_num: str,
    ht: str,
    tva: str,
    ttc: str,
    po_ref: str = "PO-2026-0142",
) -> bytes:
    iban = build_valid_iban("MA", "0117800000123456789000")
    lines = [
        f"Facture N° : {inv_num}",
        "Date d'émission : 2026-12-01",
        "Date d'échéance : 2026-12-31",
        "---",
        "Fournisseur : ATLAS LOGISTIQUE SARL",
        "ICE : 001548792000045",
        f"Réf. Commande : {po_ref}",
        "---",
        f"Total HT : {ht} MAD",
        f"TVA (20%) : {tva} MAD",
        f"Net à payer TTC : {ttc} MAD",
        f"IBAN : {iban}",
    ]
    render_pdf_lines(target, "FACTURE COMMERCIALE", "Test E2E DocuMind AI", lines)
    return target.read_bytes()


def test_e2e_nominal_stp_and_sha256_duplicate_conflict(
    client: TestClient,
    analyst_headers: dict[str, str],
    tmp_path: Path,
) -> None:
    pdf_bytes = _make_invoice_pdf(
        tmp_path / "stp_ok.pdf",
        inv_num="FAC-2026-0100",
        ht="12000.00",
        tva="2400.00",
        ttc="14400.00",
    )

    # 1. Upload initial -> HTTP 201 PENDING
    up1 = client.post(
        "/api/v1/documents/upload",
        headers=analyst_headers,
        files={"file": ("stp_ok.pdf", pdf_bytes, "application/pdf")},
    )
    assert up1.status_code == 201, up1.text
    doc_id = up1.json()["document_id"]
    assert up1.json()["status"] == "PENDING"

    # 2. Ré-upload binaire identique -> HTTP 409 Conflict (ENF-05)
    up_dup = client.post(
        "/api/v1/documents/upload",
        headers=analyst_headers,
        files={"file": ("copie_exacte.pdf", pdf_bytes, "application/pdf")},
    )
    assert up_dup.status_code == 409

    # 3. Format non supporté (.txt) -> HTTP 415
    up_bad = client.post(
        "/api/v1/documents/upload",
        headers=analyst_headers,
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert up_bad.status_code == 415

    # 4. Traitement IA & Conformité -> STP AUTO_VALIDATED
    proc = client.post(
        f"/api/v1/documents/{doc_id}/process?ocr=tesseract&llm=regex",
        headers=analyst_headers,
    )
    assert proc.status_code == 200, proc.text
    body = proc.json()
    assert body["doc_type"] == "FACTURE"
    assert body["anomalies"] == []
    assert body["global_confidence"] >= 0.85
    assert body["status"] == "AUTO_VALIDATED"


def test_e2e_hitl_tva_mismatch_validation_and_audit_snapshots(
    client: TestClient,
    analyst_headers: dict[str, str],
    auditor_headers: dict[str, str],
    tmp_path: Path,
) -> None:
    # Facture avec erreur arithmétique TVA : 12000 + 2400 != 14800 (Scénario Acte 2 Section 7.1 / 9.4)
    pdf_bytes = _make_invoice_pdf(
        tmp_path / "hitl_tva_err.pdf",
        inv_num="FAC-2026-0891",
        ht="12000.00",
        tva="2400.00",
        ttc="14800.00",
    )

    up = client.post(
        "/api/v1/documents/upload",
        headers=analyst_headers,
        files={"file": ("hitl_tva_err.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document_id"]

    proc = client.post(
        f"/api/v1/documents/{doc_id}/process?ocr=tesseract&llm=regex",
        headers=analyst_headers,
    )
    assert proc.status_code == 200
    proc_body = proc.json()
    assert proc_body["status"] == "NEEDS_REVIEW"
    assert proc_body["global_confidence"] < 0.85
    rule_codes = [a["rule_code"] for a in proc_body["anomalies"]]
    assert "TVA_MISMATCH" in rule_codes

    # Aperçu PNG pour le poste HITL Streamlit
    prev = client.get(f"/api/v1/documents/{doc_id}/preview", headers=analyst_headers)
    assert prev.status_code == 200
    assert prev.headers["content-type"] == "image/png"

    # Correction humaine HITL par l'analyste (correction TTC -> 14400.00 + résolution anomalie)
    corrected_data = dict(proc_body["extracted_data"])
    corrected_data["amount_ttc"] = {
        "value": "14400.00",
        "confidence": 1.0,
        "source_quote": "Correction HITL analyste",
    }
    anom_ids = [a["id"] for a in proc_body["anomalies"] if a.get("id")]

    val = client.patch(
        f"/api/v1/documents/{doc_id}/validate",
        headers=analyst_headers,
        json={
            "validated_data": corrected_data,
            "resolved_anomaly_ids": anom_ids,
            "decision": "VALIDATED",
        },
    )
    assert val.status_code == 200, val.text
    assert val.json()["status"] == "VALIDATED"

    # Consultation par l'AUDITOR : vérification du snapshot immuable before/after dans audit_logs
    detail = client.get(f"/api/v1/documents/{doc_id}", headers=auditor_headers)
    assert detail.status_code == 200
    history = detail.json()["audit_history"]
    assert len(history) == 1
    audit_entry = history[0]
    assert audit_entry["action"] == "MANUAL_EDIT"
    assert audit_entry["before_state"]["status"] == "NEEDS_REVIEW"
    assert audit_entry["before_state"]["data"]["amount_ttc"]["value"] == "14800.00"
    assert audit_entry["after_state"]["status"] == "VALIDATED"
    assert audit_entry["after_state"]["data"]["amount_ttc"]["value"] == "14400.00"

    # Vérification KPIs & Exports CSV/JSON
    kpis = client.get("/api/v1/analytics/kpis", headers=auditor_headers)
    assert kpis.status_code == 200
    assert kpis.json()["total_documents"] == 1

    csv_exp = client.get(
        "/api/v1/documents/export?format=csv&status=VALIDATED", headers=auditor_headers
    )
    assert csv_exp.status_code == 200
    assert "FAC-2026-0891" in csv_exp.text

    json_exp = client.get(
        "/api/v1/documents/export?format=json&status=VALIDATED", headers=auditor_headers
    )
    assert json_exp.status_code == 200
    assert len(json_exp.json()) == 1

    # Vérification pages, listing filtré, audit-logs et référentiel PO
    pages_resp = client.get(
        f"/api/v1/documents/{doc_id}/pages", headers=auditor_headers
    )
    assert pages_resp.status_code == 200
    assert pages_resp.json()["page_count"] == 1

    list_resp = client.get(
        "/api/v1/documents?status=VALIDATED&doc_type=FACTURE&vendor=ATLAS",
        headers=auditor_headers,
    )
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 1

    logs_resp = client.get("/api/v1/audit-logs", headers=auditor_headers)
    assert logs_resp.status_code == 200
    assert len(logs_resp.json()) >= 1

    po_resp = client.get("/api/v1/admin/purchase-orders", headers=auditor_headers)
    assert po_resp.status_code == 200
    assert len(po_resp.json()) >= 8
