"""Tests unitaires et E2E du Chantier Vision & Extraction (VLM multimodal, line_items, bbox & aperçu annoté)."""

import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from ai_pipeline import (
    GeminiLLMProvider,
    OllamaLLMProvider,
    StructuredExtractor,
    detect_table_regions,
    encode_images_to_png_bytes,
    get_ocr_engine,
    preprocess_document,
)
from app.models.entities import Severity
from app.schemas import ExtractedField, InvoiceExtractionSchema, LineItemSchema
from app.services.compliance_engine import ComplianceEngine
from tests.helpers import build_valid_iban, render_pdf_lines


def _make_tabular_invoice_pdf(target: Path, inv_num: str = "FAC-VLM-2026-01") -> bytes:
    iban = build_valid_iban("MA", "0117800000123456789055")
    lines = [
        f"Facture N° : {inv_num}",
        "Date d'émission : 2026-12-05",
        "Date d'échéance : 2027-01-05",
        "---",
        "Fournisseur : ATLAS LOGISTIQUE SARL",
        "ICE : 001548792000045",
        "Réf. Commande : PO-2026-0142",
        "---",
        "Désignation | Qté | PU HT | Total HT",
        "1. Transport routier national | Qté: 2 | PU HT: 3600.00 | Total HT: 7200.00",
        "2. Prestation transit & manutention | Qté: 1 | PU HT: 4800.00 | Total HT: 4800.00",
        "---",
        "Total HT : 12000.00 MAD",
        "TVA (20%) : 2400.00 MAD",
        "Net à payer TTC : 14400.00 MAD",
        f"IBAN : {iban}",
    ]
    render_pdf_lines(
        target, "FACTURE COMMERCIALE", "Test Chantier Vision & Extraction", lines
    )
    return target.read_bytes()


def test_schema_bbox_and_line_items_validation() -> None:
    fld = ExtractedField[str].model_validate(
        {
            "value": "FAC-01",
            "confidence": 0.94,
            "source_quote": "Facture N° : FAC-01",
            "bbox": [0.1, 0.2, 0.6, 0.24],
            "page": 0,
        }
    )
    assert fld.bbox == [0.1, 0.2, 0.6, 0.24]
    assert fld.page == 0

    with pytest.raises(ValidationError):
        ExtractedField[str].model_validate(
            {
                "value": "FAC-01",
                "confidence": 0.9,
                "source_quote": "x",
                "bbox": [0.1, 0.2],
            }
        )

    item = LineItemSchema.model_validate(
        {
            "description": "Serveur GPU dédié",
            "quantity": "2.00",
            "unit_price_ht": "6000.00",
            "tva_rate": "20.00",
            "line_total_ht": "12000.00",
            "confidence": 0.95,
            "bbox": [0.08, 0.40, 0.90, 0.44],
            "page": 0,
        }
    )
    assert item.line_total_ht == Decimal("12000.00")

    with pytest.raises(ValidationError):
        LineItemSchema.model_validate(
            {
                "description": "Article",
                "quantity": "1",
                "unit_price_ht": "10.00",
                "line_total_ht": "10.00",
                "unexpected_col": "nope",
            }
        )


def test_tabular_line_items_extraction_and_spatial_grounding(tmp_path: Path) -> None:
    pdf_path = tmp_path / "tabular_invoice.pdf"
    _make_tabular_invoice_pdf(pdf_path)

    pages = preprocess_document(pdf_path, dpi=200, enable_opencv=False)
    pngs = encode_images_to_png_bytes(pages)
    assert len(pngs) == 1 and pngs[0].startswith(b"\x89PNG")

    ocr_res = get_ocr_engine("tesseract").extract(pages, file_path=pdf_path)
    assert len(ocr_res.blocks) > 0
    assert any(b.norm_bbox is not None for b in ocr_res.blocks)

    extractor = StructuredExtractor(backend="regex")
    out = extractor.extract(
        doc_type="FACTURE",
        ocr_text=ocr_res.full_text,
        ocr_blocks=ocr_res.blocks,
        mean_ocr_conf=ocr_res.mean_confidence,
    )
    data = out.data
    assert data["invoice_number"]["value"] == "FAC-VLM-2026-01"
    assert data["amount_ht"]["value"] == "12000.00"
    assert data["invoice_number"].get("bbox") is not None
    assert len(data["line_items"]) == 2
    assert data["line_items"][0]["line_total_ht"] == "7200.00"
    assert data["line_items"][1]["line_total_ht"] == "4800.00"
    assert data["line_items"][0].get("bbox") is not None

    # Re-validation stricte du dictionnaire sérialisé par le schéma Pydantic v2
    validated = InvoiceExtractionSchema.model_validate(data)
    assert len(validated.line_items) == 2


def test_vlm_multimodal_payload_gemini_and_ollama_fallback() -> None:
    fake_png = b"\x89PNG\r\n\x1a\nfakepngbytes"
    expected_obj = {"doc_type": "FACTURE", "confidence": 0.97}

    class _DummyResp:
        def __init__(self, payload: dict, status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> dict:
            return self._payload

    captured_gemini: dict = {}

    def _mock_gemini_post(_self, _url: str, params=None, json=None):  # noqa: ANN001
        captured_gemini["payload"] = json
        captured_gemini["params"] = params
        return _DummyResp(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": '{"doc_type": "FACTURE", "confidence": 0.97}'}
                            ]
                        }
                    }
                ]
            }
        )

    with patch("httpx.Client.post", new=_mock_gemini_post):
        gem = GeminiLLMProvider(api_key="test-key", model="gemini-2.5-flash")
        res = gem.generate_structured(
            "sys", "usr", {"type": "object"}, images_png=[fake_png]
        )
        assert res == expected_obj
        assert gem.model_version == "gemini-vlm:gemini-2.5-flash"
        parts = captured_gemini["payload"]["contents"][0]["parts"]
        assert "inline_data" in parts[0]
        assert parts[0]["inline_data"]["mime_type"] == "image/png"

    calls: list[dict] = []

    def _mock_ollama_post(_self, _url: str, json=None):  # noqa: ANN001
        calls.append(json)
        if "images" in json["messages"][1]:
            return _DummyResp({}, status_code=404)
        return _DummyResp({"message": {"content": json_str}})

    json_str = json.dumps(expected_obj)
    with patch("httpx.Client.post", new=_mock_ollama_post):
        oll = OllamaLLMProvider(model="qwen2.5:7b", vlm_model="qwen2.5vl:7b")
        res_oll = oll.generate_structured(
            "sys", "usr", {"type": "object"}, images_png=[fake_png]
        )
        assert res_oll == expected_obj
        assert len(calls) == 2
        assert calls[0]["model"] == "qwen2.5vl:7b"
        assert "images" in calls[0]["messages"][1]
        assert calls[1]["model"] == "qwen2.5:7b"
        assert oll.model_version == "ollama:qwen2.5:7b"


def test_compliance_r1b_line_items_mismatch() -> None:
    engine = ComplianceEngine(db=None)
    base_data = {
        "amount_ht": {
            "value": "12000.00",
            "confidence": 0.95,
            "source_quote": "12000.00",
        },
        "tva_rate": {"value": "20.00", "confidence": 0.95, "source_quote": "20%"},
        "amount_tva": {
            "value": "2400.00",
            "confidence": 0.95,
            "source_quote": "2400.00",
        },
        "amount_ttc": {
            "value": "14400.00",
            "confidence": 0.95,
            "source_quote": "14400.00",
        },
        "line_items": [
            {
                "description": "Lot A",
                "quantity": "2.00",
                "unit_price_ht": "3600.00",
                "line_total_ht": "7200.00",
            },
            {
                "description": "Lot B",
                "quantity": "1.00",
                "unit_price_ht": "4800.00",
                "line_total_ht": "4800.00",
            },
        ],
    }
    rep_ok = engine.evaluate("BON_COMMANDE", base_data)
    assert not any(f.rule_code == "LINE_ITEMS_MISMATCH" for f in rep_ok.findings)

    # Injection d'une ligne falsifiée (2 x 3600 != 8500 et somme 13300 != 12000)
    bad_data = dict(base_data)
    bad_data["line_items"] = [
        {
            "description": "Lot A falsifié",
            "quantity": "2.00",
            "unit_price_ht": "3600.00",
            "line_total_ht": "8500.00",
        },
        base_data["line_items"][1],
    ]
    rep_bad = engine.evaluate("BON_COMMANDE", bad_data)
    mismatches = [f for f in rep_bad.findings if f.rule_code == "LINE_ITEMS_MISMATCH"]
    assert len(mismatches) == 2
    assert all(m.severity == Severity.CRITICAL for m in mismatches)


def test_e2e_annotated_preview_and_table_detection(
    client: TestClient,
    analyst_headers: dict[str, str],
    tmp_path: Path,
) -> None:
    # 1. Test morphologique OpenCV sur une grille de tableau synthétique
    grid_img = np.full((600, 800, 3), 255, dtype=np.uint8)
    for y in (180, 240, 300, 360):
        cv2.line(grid_img, (60, y), (740, y), (0, 0, 0), 2)
    for x in (60, 420, 540, 640, 740):
        cv2.line(grid_img, (x, 180), (x, 360), (0, 0, 0), 2)
    regions = detect_table_regions(grid_img)
    assert len(regions) >= 1
    assert 0.0 <= regions[0][0] < regions[0][2] <= 1.0

    # 2. Flux E2E complet avec aperçu annoté Bounding Boxes
    pdf_bytes = _make_tabular_invoice_pdf(tmp_path / "e2e_vlm.pdf")
    up = client.post(
        "/api/v1/documents/upload",
        headers=analyst_headers,
        files={"file": ("e2e_vlm.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document_id"]

    proc = client.post(
        f"/api/v1/documents/{doc_id}/process?ocr=tesseract&llm=regex&vlm=false",
        headers=analyst_headers,
    )
    assert proc.status_code == 200, proc.text
    body = proc.json()
    assert body["status"] == "AUTO_VALIDATED"
    assert len(body["extracted_data"]["line_items"]) == 2

    raw_prev = client.get(
        f"/api/v1/documents/{doc_id}/preview?page=0&annotated=false",
        headers=analyst_headers,
    )
    ann_prev = client.get(
        f"/api/v1/documents/{doc_id}/preview?page=0&annotated=true&highlight_field=amount_ttc",
        headers=analyst_headers,
    )
    assert raw_prev.status_code == 200 and ann_prev.status_code == 200
    assert ann_prev.headers["content-type"] == "image/png"
    assert ann_prev.content != raw_prev.content
