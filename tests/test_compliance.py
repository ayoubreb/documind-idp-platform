"""Tests unitaires exhaustifs du moteur de conformité R1–R6 et du score S_global (Section 6.3 & 8.3)."""

from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.entities import DocStatus, DocType, Document, Extraction, Severity, User
from app.services.anomaly_ml import StatisticalAnomalyDetector
from app.services.compliance_engine import (
    ComplianceEngine,
    compute_global_confidence,
    validate_iban_iso13616,
    validate_legal_tax_id,
)
from tests.helpers import build_valid_iban, corrupt_iban


def _wrap(d: dict) -> dict:
    return {
        k: {"value": v, "confidence": 0.95, "source_quote": str(v)}
        for k, v in d.items()
    }


def test_r1_tva_arithmetic_and_tolerance() -> None:
    engine = ComplianceEngine(db=None)
    # Tolérance ±0.02 acceptée
    ok_data = _wrap(
        {
            "amount_ht": "12000.00",
            "tva_rate": "20.00",
            "amount_tva": "2400.00",
            "amount_ttc": "14400.01",
        }
    )
    rep_ok = engine.evaluate("BON_COMMANDE", ok_data)
    assert not any(f.rule_code == "TVA_MISMATCH" for f in rep_ok.findings)

    # Erreur arithmétique (12000 + 2400 != 14800)
    bad_data = _wrap(
        {
            "amount_ht": "12000.00",
            "tva_rate": "20.00",
            "amount_tva": "2400.00",
            "amount_ttc": "14800.00",
        }
    )
    rep_bad = engine.evaluate("BON_COMMANDE", bad_data)
    tva_findings = [f for f in rep_bad.findings if f.rule_code == "TVA_MISMATCH"]
    assert len(tva_findings) == 1
    assert tva_findings[0].severity == Severity.CRITICAL

    # Taux TVA non réglementaire (19%)
    bad_rate = _wrap(
        {
            "amount_ht": "1000.00",
            "tva_rate": "19.00",
            "amount_tva": "190.00",
            "amount_ttc": "1190.00",
        }
    )
    rep_rate = engine.evaluate("BON_COMMANDE", bad_rate)
    assert any(f.rule_code == "TVA_MISMATCH" for f in rep_rate.findings)


def test_r2_duplicate_invoice_detection(db_session: Session) -> None:
    user = db_session.scalar(select(User))
    assert user is not None

    existing_doc = Document(
        uploaded_by=user.id,
        filename="existing.pdf",
        file_path="/tmp/existing.pdf",
        file_hash_sha256="a" * 64,
        doc_type=DocType.FACTURE,
        status=DocStatus.AUTO_VALIDATED,
    )
    db_session.add(existing_doc)
    db_session.flush()

    payload = _wrap(
        {
            "invoice_number": "FAC-2026-0891",
            "vendor_name": "ATLAS LOGISTIQUE SARL",
            "vendor_tax_id": "001548792000045",
            "po_reference": "PO-2026-0142",
            "amount_ht": "12000.00",
            "tva_rate": "20.00",
            "amount_tva": "2400.00",
            "amount_ttc": "14400.00",
        }
    )
    db_session.add(
        Extraction(
            document_id=existing_doc.id,
            raw_ocr_text="Facture FAC-2026-0891",
            ocr_engine="tesseract",
            extracted_data=payload,
            model_version="test",
        )
    )
    db_session.commit()

    rep = ComplianceEngine(db_session).evaluate("FACTURE", payload)
    assert any(
        f.rule_code == "DUPLICATE_INVOICE" and f.severity == Severity.CRITICAL
        for f in rep.findings
    )


def test_r3_iban_modulo97_iso13616() -> None:
    valid_ma = build_valid_iban("MA", "011519000001205000534921")
    valid_fr = "FR7630006000011234567890189"
    assert validate_iban_iso13616(valid_ma) is True
    assert validate_iban_iso13616(valid_fr) is True

    invalid_ma = corrupt_iban(valid_ma)
    assert validate_iban_iso13616(invalid_ma) is False

    rep = ComplianceEngine(db=None).evaluate("RIB", _wrap({"iban": invalid_ma}))
    assert any(
        f.rule_code == "INVALID_IBAN" and f.severity == Severity.CRITICAL
        for f in rep.findings
    )


def test_r4_po_matching_rapidfuzz_and_2pct_threshold(db_session: Session) -> None:
    engine = ComplianceEngine(db_session)

    # Cas nominal conforme (< 2% écart avec PO-2026-0142 = 14400.00 MAD + variante mineure nom fournisseur)
    compliant = _wrap(
        {
            "invoice_number": "FAC-OK-01",
            "vendor_name": "ATLAS LOGISTIQUE S.A.R.L",
            "vendor_tax_id": "001548792000045",
            "po_reference": "PO-2026-0142",
            "amount_ht": "12000.00",
            "tva_rate": "20.00",
            "amount_tva": "2400.00",
            "amount_ttc": "14400.00",
        }
    )
    rep_ok = engine.evaluate("FACTURE", compliant)
    assert rep_ok.matched_po_id is not None
    assert not rep_ok.findings

    # Écart > 2% (15600 TTC vs 14400 attendu = +8.33%)
    over_2pct = _wrap(
        {
            "invoice_number": "FAC-OVER-02",
            "vendor_name": "ATLAS LOGISTIQUE SARL",
            "vendor_tax_id": "001548792000045",
            "po_reference": "PO-2026-0142",
            "amount_ht": "13000.00",
            "tva_rate": "20.00",
            "amount_tva": "2600.00",
            "amount_ttc": "15600.00",
        }
    )
    rep_diff = engine.evaluate("FACTURE", over_2pct)
    assert any(
        f.rule_code == "PO_AMOUNT_DIFF" and f.severity == Severity.CRITICAL
        for f in rep_diff.findings
    )


def test_r5_regulatory_tax_id_and_expiry() -> None:
    assert validate_legal_tax_id("001548792000045") is True  # ICE 15 chiffres
    assert validate_legal_tax_id("41298765400021") is True  # SIRET 14 chiffres
    assert validate_legal_tax_id("12345") is False

    engine = ComplianceEngine(db=None, reference_date=date(2026, 12, 10))
    expired_att = _wrap(
        {
            "vendor_tax_id": "001548792000045",
            "expiry_date": "2026-10-01",
        }
    )
    rep = engine.evaluate("ATTESTATION", expired_att)
    assert any(
        f.rule_code == "REGULATORY_EXPIRED" and f.severity == Severity.MEDIUM
        for f in rep.findings
    )


def test_r6_isolation_forest_statistical_outlier() -> None:
    detector = StatisticalAnomalyDetector(db=None)
    history = [(14400.0 + (i % 4) * 120.0, 3.0) for i in range(20)]

    normal_res = detector.evaluate_from_history(
        14500.0, 3.0, history, "ATLAS LOGISTIQUE SARL"
    )
    assert normal_res is None

    outlier_res = detector.evaluate_from_history(
        185000.0, 3.0, history, "ATLAS LOGISTIQUE SARL"
    )
    assert outlier_res is not None
    assert outlier_res.rule_code == "STAT_OUTLIER_AMOUNT"
    assert outlier_res.severity == Severity.MEDIUM


def test_global_confidence_blocks_stp_on_critical_anomaly() -> None:
    s_clean = compute_global_confidence(
        s_ocr=0.96, s_classif=0.98, s_llm=0.94, s_rules=1.0, has_critical=False
    )
    assert s_clean >= 0.85

    # Même avec OCR/Classif/LLM parfaits (1.0), P_crit = 0.50 plafonne S_global <= 0.50 (< 0.85)
    s_crit = compute_global_confidence(
        s_ocr=1.0, s_classif=1.0, s_llm=1.0, s_rules=0.50, has_critical=True
    )
    assert s_crit < 0.85
