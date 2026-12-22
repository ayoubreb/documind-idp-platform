"""Tests unitaires des contrats Pydantic v2 (Section 4.3 & Section 8.3)."""

from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.schemas import (
    AttestationExtractionSchema,
    ExtractedField,
    InvoiceExtractionSchema,
    PurchaseOrderExtractionSchema,
    RibExtractionSchema,
)


def _ef(val, conf: float = 0.95, quote: str | None = "OCR quote"):
    return {"value": val, "confidence": conf, "source_quote": quote}


def _valid_invoice_payload() -> dict:
    return {
        "invoice_number": _ef("FAC-2026-0891"),
        "issue_date": _ef("2026-12-01"),
        "due_date": _ef("2026-12-31"),
        "vendor_name": _ef("ATLAS LOGISTIQUE SARL"),
        "vendor_tax_id": _ef("001548792000045"),
        "po_reference": _ef("PO-2026-0142"),
        "amount_ht": _ef("12000.00"),
        "tva_rate": _ef("20.00"),
        "amount_tva": _ef("2400.00"),
        "amount_ttc": _ef("14400.00"),
        "currency": _ef("MAD"),
        "iban": _ef("MA64011519000001205000534921"),
    }


def test_invoice_schema_valid_types() -> None:
    model = InvoiceExtractionSchema.model_validate(_valid_invoice_payload())
    assert model.amount_ht.value == Decimal("12000.00")
    assert model.issue_date.value == date(2026, 12, 1)
    assert model.invoice_number.confidence == 0.95


def test_schema_rejects_extra_fields() -> None:
    payload = _valid_invoice_payload()
    payload["unexpected_hallucinated_field"] = _ef("forbidden")
    with pytest.raises(ValidationError):
        InvoiceExtractionSchema.model_validate(payload)

    with pytest.raises(ValidationError):
        ExtractedField[str].model_validate(
            {"value": "abc", "confidence": 0.9, "source_quote": "abc", "extra_key": 1}
        )


def test_confidence_bounds_enforced() -> None:
    with pytest.raises(ValidationError):
        ExtractedField[str].model_validate(
            {"value": "X", "confidence": 1.25, "source_quote": "X"}
        )

    with pytest.raises(ValidationError):
        ExtractedField[str].model_validate(
            {"value": "X", "confidence": -0.05, "source_quote": "X"}
        )


def test_null_fields_accepted_without_hallucination() -> None:
    payload = _valid_invoice_payload()
    payload["iban"] = {"value": None, "confidence": 0.0, "source_quote": None}
    payload["due_date"] = {"value": None, "confidence": 0.0, "source_quote": None}
    model = InvoiceExtractionSchema.model_validate(payload)
    assert model.iban.value is None
    assert model.due_date.value is None


def test_po_rib_attestation_schemas() -> None:
    po = PurchaseOrderExtractionSchema.model_validate(
        {
            "po_number": _ef("PO-2026-0142"),
            "issue_date": _ef("2026-11-15"),
            "delivery_date": _ef("2026-11-30"),
            "vendor_name": _ef("ATLAS LOGISTIQUE SARL"),
            "vendor_tax_id": _ef("001548792000045"),
            "buyer_name": _ef("DOCUMIND HOLDING SA"),
            "amount_ht": _ef("12000.00"),
            "tva_rate": _ef("20.00"),
            "amount_tva": _ef("2400.00"),
            "amount_ttc": _ef("14400.00"),
            "currency": _ef("MAD"),
        }
    )
    assert po.amount_ttc.value == Decimal("14400.00")

    rib = RibExtractionSchema.model_validate(
        {
            "account_holder": _ef("ATLAS LOGISTIQUE SARL"),
            "bank_name": _ef("Attijariwafa Bank"),
            "iban": _ef("FR7630006000011234567890189"),
            "bic": _ef("AGRIFRPP"),
            "rib_key": _ef("89"),
            "domiciliation": _ef("Casablanca Centre"),
            "currency": _ef("EUR"),
        }
    )
    assert rib.currency.value == "EUR"

    att = AttestationExtractionSchema.model_validate(
        {
            "attestation_type": _ef("ATTESTATION DE REGULARITE FISCALE"),
            "certificate_number": _ef("ATT-2026-001"),
            "vendor_name": _ef("ATLAS LOGISTIQUE SARL"),
            "vendor_tax_id": _ef("001548792000045"),
            "issuing_authority": _ef("DGI"),
            "issue_date": _ef("2026-06-01"),
            "expiry_date": _ef("2027-06-01"),
        }
    )
    assert att.expiry_date.value == date(2027, 6, 1)
