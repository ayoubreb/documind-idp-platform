"""Étape 2/2 : Calibration STP Conformal depuis OOF classifieur & Évaluation CV Fraude ML."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
for p in (str(ROOT_DIR), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ai_pipeline.classifier import _validate_safe_path  # noqa: E402
from app.services.active_learning import STPMetaCalibrator  # noqa: E402
from app.services.anomaly_ml import (  # noqa: E402
    _HybridFraudEngine,
    load_tabular_fraud_csv,
)


def run_stage2_calibration(
    oof_csv: str | Path = "datasets/smoke_150/oof_classifier_preds.csv",
    fraud_csv: Optional[str | Path] = None,
    out_dir: str | Path = "models_registry",
    report_out: str | Path = "datasets/smoke_150/stage2_calibration_report.json",
    save_models: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Exécute la calibration Conformal STP sur OOF et l'évaluation CV sans fuite de FraudMLDetector."""
    safe_oof_csv = _validate_safe_path(oof_csv)
    calibrator = STPMetaCalibrator(alpha=0.10)
    stp_metrics = calibrator.fit_from_oof_predictions(
        oof_csv_path=safe_oof_csv, seed=seed
    )

    if fraud_csv is not None:
        safe_fraud_csv = _validate_safe_path(fraud_csv)
        x_ext, y_ext, ts_ext = load_tabular_fraud_csv(safe_fraud_csv)
        fraud_engine = _HybridFraudEngine(
            x_data=x_ext, y_data=y_ext, created_at=ts_ext, seed=seed
        )
        fraud_source = str(safe_fraud_csv)
    else:
        fraud_engine = _HybridFraudEngine(seed=seed)
        fraud_source = "temporal_6m_3000rows_8pct_v3"

    # Vérification exacte de l'additivité Shapley sur un cas nominal et un cas risqué
    sample_probes = [
        np.array([1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.05, 0.04], dtype=np.float64),
        np.array([1.45, 22.0, 3.0, 1.0, 0.85, 0.50, 0.72, 0.25], dtype=np.float64),
    ]
    shap_errors = []
    for vec in sample_probes:
        base_val, full_pred, shap_vals = fraud_engine.explain_exact_shap(vec)
        shap_errors.append(abs((base_val + float(np.sum(shap_vals))) - full_pred))

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "stp_calibration": stp_metrics,
        "fraud_evaluation": {
            "source": fraud_source,
            "temporal_split_metrics": fraud_engine.temporal_metrics,
            "holdout_metrics": fraud_engine.validation_metrics,
            "cv_5fold_metrics": fraud_engine.cv_metrics,
            "shap_max_additivity_error": float(max(shap_errors)),
        },
    }

    report_path = _validate_safe_path(report_out)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if save_models:
        reg_dir = _validate_safe_path(out_dir)
        reg_dir.mkdir(parents=True, exist_ok=True)
        cal_pkl_path = _validate_safe_path(reg_dir / "stp_meta_calibrator.pkl")
        cal_report_path = _validate_safe_path(
            reg_dir / "stage2_calibration_report.json"
        )
        with cal_pkl_path.open("wb") as fh:
            pickle.dump(calibrator, fh)
        cal_report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return report


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Étape 2/2 : Calibration STP Conformal (OOF) et évaluation CV Fraude ML."
    )
    parser.add_argument(
        "--oof-csv",
        default="datasets/smoke_150/oof_classifier_preds.csv",
        help="Chemin du CSV OOF généré par ai_pipeline/classifier.py.",
    )
    parser.add_argument(
        "--fraud-csv",
        default=None,
        help="CSV tabulaire optionnel aligné sur les 8 features FRAUD_FEATURE_SPECS.",
    )
    parser.add_argument("--out-dir", default="models_registry")
    parser.add_argument(
        "--report-out",
        default="datasets/smoke_150/stage2_calibration_report.json",
    )
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    rep = run_stage2_calibration(
        oof_csv=args.oof_csv,
        fraud_csv=args.fraud_csv,
        out_dir=args.out_dir,
        report_out=args.report_out,
        save_models=args.save_models,
        seed=args.seed,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
