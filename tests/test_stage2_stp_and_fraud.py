"""Tests unitaires de l'Étape 2/2 : Calibration STP (heuristique/shadow/actif), Split Temporel 6 mois & Recall@FPR=5%."""

import csv
import json
import logging
import random
from pathlib import Path

import pytest

from ai_pipeline.calibrate_stage2 import run_stage2_calibration
from ai_pipeline.classifier import _validate_safe_path
from app.services.active_learning import STPMetaCalibrator
from app.services.anomaly_ml import (
    FRAUD_FEATURE_SPECS,
    _HybridFraudEngine,
    load_tabular_fraud_csv,
)


def _ensure_oof_csv(tmp_path: Path) -> Path:
    smoke_oof = Path("datasets/smoke_150/oof_classifier_preds.csv")
    if smoke_oof.exists():
        return smoke_oof

    oof_file = tmp_path / "oof_classifier_preds.csv"
    rng = random.Random(42)
    classes = ("FACTURE", "BON_COMMANDE", "RIB", "ATTESTATION", "AUTRE")
    with oof_file.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "doc_id",
                "true_label",
                "pred_label",
                "confidence_max",
                "prob_ATTESTATION",
                "prob_BON_COMMANDE",
                "prob_FACTURE",
                "prob_RIB",
            ],
        )
        writer.writeheader()
        for i in range(90):
            true_lbl = classes[i % len(classes)]
            if true_lbl == "AUTRE":
                pred_lbl = "AUTRE"
                conf = round(rng.uniform(0.42, 0.72), 4)
            else:
                conf = round(rng.uniform(0.64, 0.96), 4)
                pred_lbl = true_lbl if conf >= 0.70 else "AUTRE"
            writer.writerow(
                {
                    "doc_id": f"doc_{i:05d}",
                    "true_label": true_lbl,
                    "pred_label": pred_lbl,
                    "confidence_max": conf,
                    "prob_ATTESTATION": 0.25,
                    "prob_BON_COMMANDE": 0.25,
                    "prob_FACTURE": 0.25,
                    "prob_RIB": 0.25,
                }
            )
    return oof_file


def test_stp_calibrator_three_tiers_heuristic_shadow_and_active(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    oof_csv = _ensure_oof_csv(tmp_path)
    cal = STPMetaCalibrator(
        alpha=0.10, min_hitl_for_active=60, min_exceptions_for_active=10
    )

    # Palier 1 : 0 HITL (< 20) -> heuristique 0.85 seule
    m_oof = cal.fit_from_oof_predictions(oof_csv, seed=42)
    assert m_oof["oof_samples"] >= 90
    assert 0.75 <= m_oof["cv_roc_auc"] < 1.0
    assert 0.0 <= m_oof["cv_brier_score"] <= 0.20
    assert m_oof["deployment_mode"] == "heuristic"
    assert m_oof["shadow_stp_threshold"] is None
    assert m_oof["recommended_stp_threshold"] == 0.85
    assert "heuristic_fallback" in m_oof["threshold_policy"]

    # Palier 2a : 20 <= HITL < 60 (ex: 30 HITL, 12 exceptions) -> mode shadow (logge sans remplacer 0.85)
    pos_vec = [0.94, 0.92, 0.91, 1.0, 0.95, 0.88, 0.95]
    neg_vec = [0.62, 0.58, 0.55, 0.50, 0.60, 0.45, 0.45]
    with caplog.at_level(logging.INFO):
        m_shadow_count = cal.fit_from_oof_predictions(
            oof_csv,
            hitl_x=[pos_vec] * 18 + [neg_vec] * 12,
            hitl_y=[1] * 18 + [0] * 12,
            seed=42,
        )
    assert m_shadow_count["deployment_mode"] == "shadow"
    assert m_shadow_count["recommended_stp_threshold"] == 0.85
    assert 0.75 <= float(m_shadow_count["shadow_stp_threshold"]) <= 0.95
    assert "shadow" in m_shadow_count["threshold_policy"]
    assert any("[shadow]" in rec.message for rec in caplog.records)

    # Palier 2b : >= 60 HITL mais < 10 exceptions (ex: 65 HITL dont 6 exceptions) -> reste en mode shadow
    m_shadow_exc = cal.fit_from_oof_predictions(
        oof_csv,
        hitl_x=[pos_vec] * 59 + [neg_vec] * 6,
        hitl_y=[1] * 59 + [0] * 6,
        seed=42,
    )
    assert m_shadow_exc["deployment_mode"] == "shadow"
    assert m_shadow_exc["recommended_stp_threshold"] == 0.85
    assert m_shadow_exc["hitl_exceptions_used"] == 6

    # Palier 3 : >= 60 HITL ET >= 10 exceptions (ex: 65 HITL dont 15 exceptions) -> mode actif
    m_active = cal.fit_from_oof_predictions(
        oof_csv,
        hitl_x=[pos_vec] * 50 + [neg_vec] * 15,
        hitl_y=[1] * 50 + [0] * 15,
        seed=42,
    )
    assert m_active["deployment_mode"] == "active"
    assert "conformal_calibrated" in m_active["threshold_policy"]
    assert 0.75 <= m_active["recommended_stp_threshold"] <= 0.95


def test_fraud_ml_engine_3000_temporal_split_and_recall_at_fpr_5pct(
    tmp_path: Path,
) -> None:
    engine = _HybridFraudEngine(seed=42)

    assert engine.created_at is not None and len(engine.created_at) == 3000
    assert 0.06 <= engine.fraud_rate <= 0.10

    tm = engine.temporal_metrics
    assert "temporal" in tm["split_policy"]
    assert tm["total_samples"] == 3000
    assert tm["train_samples"] > tm["val_samples"] > 0 and tm["test_samples"] > 0
    assert 0.90 <= tm["roc_auc"] < 0.999
    assert tm["pr_auc"] >= 0.80
    assert tm["f1_score"] >= 0.85
    assert 0.0 <= tm["brier_score"] <= 0.12
    assert 0.75 <= tm["recall_at_fpr_5pct"] <= 1.0

    assert engine.cv_metrics["cv_folds"] == 5
    assert 0.90 <= engine.cv_metrics["roc_auc"] < 0.999
    assert 0.75 <= engine.cv_metrics["recall_at_fpr_5pct"] <= 1.0

    # Chargement CSV tabulaire externe aligné sur FRAUD_FEATURE_SPECS (+ created_at)
    ext_csv = tmp_path / "external_fraud.csv"
    cols = [name for name, _ in FRAUD_FEATURE_SPECS] + ["is_fraud", "created_at"]
    with ext_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for i in range(60):
            is_f = 1 if i % 10 == 0 else 0
            row = {
                name: (0.05 if not is_f else 0.75) for name, _ in FRAUD_FEATURE_SPECS
            }
            row["amount_ratio_vs_ref"] = 1.0 + (0.03 * (i % 4)) if not is_f else 1.85
            row["po_overrun_pct"] = 0.5 if not is_f else 28.0
            row["is_fraud"] = is_f
            month = min(6, (i // 10) + 1)
            row["created_at"] = f"2026-0{month}-15T10:00:00+00:00"
            w.writerow(row)

    x_ext, y_ext, ts_ext = load_tabular_fraud_csv(ext_csv)
    assert x_ext.shape == (60, 8)
    assert ts_ext is not None and len(ts_ext) == 60
    ext_engine = _HybridFraudEngine(
        x_data=x_ext, y_data=y_ext, created_at=ts_ext, seed=42
    )
    assert ext_engine.temporal_metrics["recall_at_fpr_5pct"] >= 0.80


def test_stage2_calibration_runner_end_to_end(tmp_path: Path) -> None:
    oof_csv = _ensure_oof_csv(tmp_path)
    rep_file = tmp_path / "stage2_report.json"

    rep = run_stage2_calibration(
        oof_csv=oof_csv,
        out_dir=tmp_path / "registry",
        report_out=rep_file,
        save_models=True,
        seed=42,
    )
    assert rep_file.exists()
    assert (tmp_path / "registry" / "stp_meta_calibrator.pkl").exists()
    parsed = json.loads(rep_file.read_text(encoding="utf-8"))
    assert parsed["fraud_evaluation"]["shap_max_additivity_error"] < 1e-5
    assert "recall_at_fpr_5pct" in parsed["fraud_evaluation"]["temporal_split_metrics"]
    assert (
        parsed["stp_calibration"]["oof_samples"]
        == rep["stp_calibration"]["oof_samples"]
    )


def test_validate_safe_path_blocks_traversal_and_allows_tmp_and_cwd(
    tmp_path: Path,
) -> None:
    safe_tmp = _validate_safe_path(tmp_path / "subdir" / "model.pkl")
    assert safe_tmp.name == "model.pkl"

    with pytest.raises(ValueError, match="\\.\\."):
        _validate_safe_path("../outside_secret.pkl")

    with pytest.raises(ValueError, match="hors des racines"):
        _validate_safe_path(
            tmp_path / "ok.pkl", allowed_roots=[Path.cwd() / "nonexistent_root_xyz"]
        )
