"""Tests unitaires pour `datasets/build_doc_dataset.py` et `ai_pipeline/classifier.py`."""

import csv
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

from ai_pipeline.classifier import DocumentClassifier, train_from_manifest

_BUILDER_PATH = (
    Path(__file__).resolve().parent.parent / "datasets" / "build_doc_dataset.py"
)
if not _BUILDER_PATH.exists():
    pytest.skip(
        "datasets/build_doc_dataset.py absent (exclu de Git)", allow_module_level=True
    )

_SPEC = importlib.util.spec_from_file_location(
    "documind_build_doc_dataset", _BUILDER_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
builder = importlib.util.module_from_spec(_SPEC)
sys.modules["documind_build_doc_dataset"] = builder
_SPEC.loader.exec_module(builder)

DATASET_CLASSES = builder.DATASET_CLASSES
_build_document_html = builder._build_document_html
_prepare_hf_french_invoices_tasks = builder._prepare_hf_french_invoices_tasks
apply_realistic_degradation = builder.apply_realistic_degradation
build_doc_dataset = builder.build_doc_dataset
build_template_specs = builder.build_template_specs
generate_vendors = builder.generate_vendors
render_html_to_pdf = builder.render_html_to_pdf
verify_zero_leakage = builder.verify_zero_leakage


def _iban_is_valid(iban: str) -> bool:
    rearranged = iban[4:] + iban[:4]
    digits = "".join(
        ch if ch.isdigit() else str(ord(ch) - ord("A") + 10) for ch in rearranged
    )
    return int(digits) % 97 == 1


def test_vendors_ibans_and_zero_leakage_assignment() -> None:
    vendors = generate_vendors(num_vendors=55, cv_folds=5, seed=42)
    templates = build_template_specs(cv_folds=5, seed=42)

    assert len(vendors) == 55
    assert len({v.vendor_ice for v in vendors}) == 55
    assert len(templates) == 20

    for v in vendors:
        assert len(v.vendor_ice) == 15 and v.vendor_ice.isdigit()
        assert len(v.rib_24) == 24 and v.rib_24.isdigit()
        assert v.iban.startswith("MA") and len(v.iban) == 28
        assert _iban_is_valid(v.iban)

    # Vérifie l'absence totale d'intersection entre splits et blocs CV
    v_by_split = {
        s: {v.vendor_ice for v in vendors if v.split == s}
        for s in ("train", "val", "test")
    }
    t_by_split = {
        s: {t.template_id for t in templates if t.split == s}
        for s in ("train", "val", "test")
    }
    assert not (v_by_split["train"] & v_by_split["val"])
    assert not (v_by_split["train"] & v_by_split["test"])
    assert not (v_by_split["val"] & v_by_split["test"])
    assert not (t_by_split["train"] & t_by_split["val"])
    assert not (t_by_split["train"] & t_by_split["test"])
    assert not (t_by_split["val"] & t_by_split["test"])


def test_verify_zero_leakage_detects_cross_split_and_cv_leaks() -> None:
    bad_rows_split = [
        {
            "split": "train",
            "cv_group_id": "train_0",
            "vendor_ice": "ICE_1",
            "template_id": "tpl_01",
        },
        {
            "split": "test",
            "cv_group_id": "test",
            "vendor_ice": "ICE_1",
            "template_id": "tpl_02",
        },
    ]
    with pytest.raises(AssertionError, match="vendor_ice"):
        verify_zero_leakage(bad_rows_split)

    bad_rows_cv_tpl = [
        {
            "split": "train",
            "cv_group_id": "train_0",
            "vendor_ice": "ICE_1",
            "template_id": "tpl_01",
        },
        {
            "split": "train",
            "cv_group_id": "train_1",
            "vendor_ice": "ICE_2",
            "template_id": "tpl_01",
        },
    ]
    with pytest.raises(AssertionError, match="template_id CV"):
        verify_zero_leakage(bad_rows_cv_tpl)


def test_html_pdf_rendering_and_degradation(tmp_path: Path) -> None:
    import random

    vendors = generate_vendors(num_vendors=12, cv_folds=3, seed=7)
    templates = build_template_specs(cv_folds=3, seed=7)
    two_page_tpl = next(t for t in templates if t.two_pages)

    html_str = _build_document_html(
        label="FACTURE",
        vendor=vendors[0],
        tpl=two_page_tpl,
        doc_index=1,
        rng=random.Random(7),
        buyer_name="ACHETEUR TEST SA",
    )
    pdf_file = tmp_path / "sample_2p.pdf"
    render_html_to_pdf(html_str, pdf_file)
    assert pdf_file.exists()

    with fitz.open(pdf_file) as doc:
        assert len(doc) >= 1
        pix = doc[0].get_pixmap(matrix=fitz.Matrix(120 / 72.0, 120 / 72.0), alpha=False)
        img = (
            np.frombuffer(pix.samples, dtype=np.uint8)
            .reshape(pix.height, pix.width, 3)
            .copy()
        )

    degraded = apply_realistic_degradation(img, seed=42)
    assert degraded.shape == img.shape
    assert degraded.dtype == np.uint8


def test_end_to_end_manifest_zero_leakage_grouped_cv_and_oof(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Construit 75 docs avec OCR simulé déterministe (sur texte HTML) puis entraîne DocumentClassifier."""
    import re

    class _FastOcrFromHtml:
        def extract(self, images, file_path=None):
            return SimpleNamespace(full_text="", engine_name="paddleocr-v4")

    orig_process = builder._process_single_task

    def _fast_process(task):
        if task["source"] == "synthetic":
            txt_path = Path(task["ocr_text_path"])
            pdf_path = Path(task["pdf_path"])
            txt_path.parent.mkdir(parents=True, exist_ok=True)
            pdf_path.parent.mkdir(parents=True, exist_ok=True)
            plain = re.sub(r"<[^>]+>", " ", task["html_str"])
            plain = re.sub(r"\s+", " ", plain).strip()
            pdf_path.write_bytes(b"%PDF-1.4\n%stub\n")
            txt_path.write_text(plain, encoding="utf-8")
            return {
                **task["row_meta"],
                "ocr_engine": "tesseract",
                "skipped": False,
            }
        return orig_process(task)

    monkeypatch.setattr(builder, "_process_single_task", _fast_process)

    manifest_path = build_doc_dataset(
        output_dir=tmp_path / "ds",
        n_docs=75,
        num_vendors=25,
        cv_folds=5,
        seed=42,
        workers=1,
    )
    assert manifest_path.exists()

    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 75
    assert {r["label"] for r in rows} == set(DATASET_CLASSES)
    assert all(r["ocr_engine"] in {"paddle", "tesseract"} for r in rows)
    verify_zero_leakage(rows)

    # Test de la reprise incrémentale (skip automatique si .txt existe)
    res_skip = orig_process(
        {
            "source": "synthetic",
            "pdf_path": str(Path(rows[0]["pdf_path"])),
            "ocr_text_path": str(Path(rows[0]["ocr_text_path"])),
            "cached_engine": "tesseract",
            "row_meta": rows[0],
        }
    )
    assert res_skip["skipped"] is True

    oof_path = tmp_path / "oof_classifier_preds.csv"
    model_path = tmp_path / "registry" / "clf.pkl"
    clf, report, test_metrics = train_from_manifest(
        manifest_path=manifest_path,
        oof_out_path=oof_path,
        model_out_path=model_path,
        c_grid=(0.1, 0.5, 1.0, 2.0),
    )

    assert isinstance(clf, DocumentClassifier)
    assert report.best_c in {0.1, 0.5, 1.0, 2.0}
    assert report.calibration_split == "val"
    assert 0.35 <= report.rejection_threshold <= 0.90
    assert report.brier_score is not None and 0.0 <= report.brier_score <= 2.0
    assert "test_f1_macro" in test_metrics
    assert "test_autre_fpr" in test_metrics
    assert len(test_metrics["confusion_matrix"]) >= 4
    assert oof_path.exists() and model_path.exists()

    with oof_path.open("r", encoding="utf-8", newline="") as fh:
        oof_rows = list(csv.DictReader(fh))
    train_count = sum(1 for r in rows if r["split"] == "train")
    assert len(oof_rows) == train_count
    assert {"doc_id", "true_label", "pred_label", "confidence_max"}.issubset(
        oof_rows[0].keys()
    )


def test_hf_french_invoices_preserves_native_splits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    img = Image.new("RGB", (64, 64), color=(255, 255, 255))
    fake_hf = {
        "train": [{"image": img}, {"image": img}],
        "validation": [{"image": img}],
        "test": [{"image": img}],
    }
    monkeypatch.setitem(
        __import__("sys").modules,
        "datasets",
        SimpleNamespace(load_dataset=lambda name: fake_hf),
    )
    tasks = _prepare_hf_french_invoices_tasks(
        tmp_path, max_samples=4, seed=42, force=True
    )
    splits = {t["row_meta"]["split"] for t in tasks}
    assert splits == {"train", "val", "test"}
    assert all(t["row_meta"]["label"] == "FACTURE" for t in tasks)
