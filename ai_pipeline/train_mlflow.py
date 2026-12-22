"""Continuous Training (CT) rapide avec MLflow, snapshot OCR léger & Quality Gate F1."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
for p in (str(ROOT_DIR), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ai_pipeline.calibrate_stage2 import run_stage2_calibration  # noqa: E402
from ai_pipeline.classifier import (  # noqa: E402
    ALL_EVAL_CLASSES,
    BOOTSTRAP_CORPUS,
    ClassifierTrainingReport,
    DocumentClassifier,
    _validate_safe_path,
    clean_ocr_text,
    compute_autre_fpr,
    compute_multiclass_brier_score,
    export_oof_predictions,
)


def export_ci_ocr_snapshot(
    manifest_path: str | Path = "datasets/manifest.csv",
    out_jsonl: str | Path = "datasets/ci_ocr_snapshot.jsonl",
    target_docs: int = 180,
    seed: int = 42,
) -> Path:
    """Exporte un snapshot stratifié léger (< 500 Ko) de textes OCR pour l'entraînement CI en < 30s."""
    safe_manifest = _validate_safe_path(manifest_path)
    safe_out = _validate_safe_path(out_jsonl)
    if not safe_manifest.exists():
        raise FileNotFoundError(f"Manifest introuvable : {safe_manifest}")

    with safe_manifest.open("r", encoding="utf-8", newline="") as fh:
        all_rows = list(csv.DictReader(fh))

    rng = random.Random(seed)
    buckets: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in all_rows:
        key = (row["split"], row["label"], row.get("cv_group_id") or row["split"])
        buckets.setdefault(key, []).append(row)

    total_avail = max(1, len(all_rows))
    selected: list[dict[str, Any]] = []

    for key in sorted(buckets.keys()):
        group_rows = list(buckets[key])
        rng.shuffle(group_rows)
        quota = max(2, round(target_docs * (len(group_rows) / total_avail)))
        for r in group_rows[:quota]:
            txt_p = Path(r["ocr_text_path"])
            if not txt_p.is_absolute():
                cand = ROOT_DIR / txt_p
                txt_p = cand if cand.exists() else safe_manifest.parent / txt_p
            safe_txt = _validate_safe_path(txt_p)
            if not safe_txt.exists():
                continue
            ocr_text = clean_ocr_text(safe_txt.read_text(encoding="utf-8"))[:1800]
            if not ocr_text:
                continue
            selected.append(
                {
                    "doc_id": r["doc_id"],
                    "label": r["label"],
                    "split": r["split"],
                    "cv_group_id": r.get("cv_group_id") or r["split"],
                    "vendor_ice": r["vendor_ice"],
                    "template_id": r["template_id"],
                    "source": r.get("source", "synthetic"),
                    "text": ocr_text,
                }
            )

    selected.sort(key=lambda item: str(item["doc_id"]))
    safe_out.parent.mkdir(parents=True, exist_ok=True)
    with safe_out.open("w", encoding="utf-8", newline="\n") as out_fh:
        for rec in selected:
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    size_kb = safe_out.stat().st_size / 1024.0
    if size_kb >= 500.0:
        raise ValueError(f"Snapshot CI trop volumineux ({size_kb:.1f} Ko >= 500 Ko)")
    return safe_out


def _build_fallback_snapshot_records() -> list[dict[str, Any]]:
    """Fallback léger autonome si ni snapshot ni manifest ne sont présents."""
    records: list[dict[str, Any]] = []
    autre_samples = [
        "DEVIS PROPOSITION COMMERCIALE Estimation HT TVA 20% Offre valable 30 jours Bon pour accord",
        "BON DE LIVRAISON MARCHANDISES Réception colis Quantité livrée Visa magasinier sans réserve",
        "CONTRAT CADRE DE PRESTATION Article 1 Objet Durée Préavis Tribunal de Commerce",
        "COURRIER DE RELANCE Direction Financière Vérification solde compte client correspondance",
        "CONDITIONS GENERALES DE VENTE CGV Champ d'application Réserve de propriété Pénalités",
        "EXTRAIT DE RELEVE DE COMPTE BANCAIRE MENSUEL Ancien solde Débit Crédit Nouveau solde",
    ]
    full_pairs = list(BOOTSTRAP_CORPUS) * 3 + [
        (txt, "AUTRE") for txt in autre_samples * 5
    ]
    splits = ("train", "train", "train", "val", "test")
    for idx, (txt, lbl) in enumerate(full_pairs):
        sp = splits[idx % len(splits)]
        gid = f"train_{(idx // 5) % 5}" if sp == "train" else sp
        records.append(
            {
                "doc_id": f"boot_{idx:04d}",
                "label": lbl,
                "split": sp,
                "cv_group_id": gid,
                "vendor_ice": f"ICE_{gid}_{idx % 7}",
                "template_id": f"tpl_{gid}",
                "source": "bootstrap_fallback",
                "text": clean_ocr_text(txt),
            }
        )
    return records


def load_snapshot_records(
    snapshot_path: str | Path = "datasets/ci_ocr_snapshot.jsonl",
    manifest_fallback: str | Path = "datasets/manifest.csv",
) -> list[dict[str, Any]]:
    """Charge le snapshot OCR JSONL (le génère depuis manifest.csv si absent)."""
    safe_snap = _validate_safe_path(snapshot_path)
    if not safe_snap.exists():
        safe_manifest = _validate_safe_path(manifest_fallback)
        if safe_manifest.exists():
            export_ci_ocr_snapshot(manifest_path=safe_manifest, out_jsonl=safe_snap)
        else:
            return _build_fallback_snapshot_records()

    records: list[dict[str, Any]] = []
    with safe_snap.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def _build_candidate_pipelines(
    min_df: int = 1, max_df: float = 0.95
) -> dict[str, tuple[Pipeline, dict[str, Any]]]:
    """Construit 3 candidats partageant la même FeatureUnion TF-IDF Mots + Caractères."""

    def _make_features() -> FeatureUnion:
        return FeatureUnion(
            transformer_list=[
                (
                    "word_tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=6000,
                        min_df=min_df,
                        max_df=max_df,
                        sublinear_tf=True,
                        lowercase=True,
                    ),
                ),
                (
                    "char_tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        max_features=8000,
                        min_df=min_df,
                        max_df=max_df,
                        sublinear_tf=True,
                        lowercase=True,
                    ),
                ),
            ]
        )

    return {
        "CalibratedLogisticRegression": (
            Pipeline(
                [
                    ("features", _make_features()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            estimator=LogisticRegression(
                                C=2.0,
                                class_weight="balanced",
                                max_iter=1000,
                                random_state=42,
                            ),
                            cv=3,
                            method="sigmoid",
                        ),
                    ),
                ]
            ),
            {
                "model_type": "CalibratedLogisticRegression",
                "C": 2.0,
                "calibration": "sigmoid",
            },
        ),
        "CalibratedLinearSVC": (
            Pipeline(
                [
                    ("features", _make_features()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            estimator=LinearSVC(
                                C=1.0,
                                class_weight="balanced",
                                random_state=42,
                            ),
                            cv=3,
                            method="sigmoid",
                        ),
                    ),
                ]
            ),
            {"model_type": "CalibratedLinearSVC", "C": 1.0, "calibration": "sigmoid"},
        ),
        "CalibratedComplementNB": (
            Pipeline(
                [
                    ("features", _make_features()),
                    (
                        "clf",
                        CalibratedClassifierCV(
                            estimator=ComplementNB(alpha=0.5),
                            cv=3,
                            method="sigmoid",
                        ),
                    ),
                ]
            ),
            {
                "model_type": "CalibratedComplementNB",
                "alpha": 0.5,
                "calibration": "sigmoid",
            },
        ),
    }


def enforce_f1_quality_gate(best_f1: float, min_f1_threshold: float = 0.85) -> None:
    """Bloque la promotion du modèle si F1-macro est sous le seuil qualité MLOps."""
    if best_f1 < min_f1_threshold:
        raise ValueError(
            f"Model validation failed: f1_macro={best_f1:.4f} < MIN_F1_THRESHOLD={min_f1_threshold:.4f}"
        )


def _evaluate_candidate(
    base_pipe: Pipeline,
    train_texts: list[str],
    train_labels: list[str],
    train_groups: list[str],
    val_texts: list[str],
    val_labels: list[str],
    test_texts: list[str],
    test_labels: list[str],
) -> dict[str, Any]:
    """Évalue un candidat en StratifiedGroupKFold sans fuite, calibre le rejet AUTRE sur val et score test."""
    x_tr = np.array(train_texts, dtype=object)
    y_tr = np.array(train_labels, dtype=object)
    g_tr = np.array(train_groups, dtype=object)
    target_classes = sorted({lbl for lbl in train_labels if lbl != "AUTRE"})

    n_splits = min(5, max(2, len(set(train_groups))))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = np.zeros((len(train_texts), len(target_classes)), dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr_idx, va_idx in splitter.split(x_tr, y_tr, g_tr):
            in_dist = [i for i in tr_idx if y_tr[i] != "AUTRE"]
            fold_pipe = clone(base_pipe)
            fold_pipe.fit(x_tr[in_dist].tolist(), y_tr[in_dist].tolist())
            fold_cls = [str(c) for c in fold_pipe.classes_]
            fold_p = fold_pipe.predict_proba(x_tr[va_idx].tolist())
            col_map = {cls: pos for pos, cls in enumerate(fold_cls)}
            for j, t_cls in enumerate(target_classes):
                if t_cls in col_map:
                    oof_probs[va_idx, j] = fold_p[:, col_map[t_cls]]

        # Ajustement sur tout le split train (hors AUTRE)
        full_pipe = clone(base_pipe)
        train_in_dist_x = [
            t for t, lbl in zip(train_texts, train_labels) if lbl != "AUTRE"
        ]
        train_in_dist_y = [lbl for lbl in train_labels if lbl != "AUTRE"]
        full_pipe.fit(train_in_dist_x, train_in_dist_y)

    helper_clf = DocumentClassifier()
    val_probs = full_pipe.predict_proba(val_texts)
    pipe_classes = [str(c) for c in full_pipe.classes_]
    best_th, _, val_autre_fpr = helper_clf.calibrate_rejection_threshold(
        cal_probs=val_probs,
        cal_classes=pipe_classes,
        cal_true_labels=val_labels,
    )

    # Métriques OOF avec seuil calibré sur val
    oof_max = np.max(oof_probs, axis=1)
    oof_top = np.argmax(oof_probs, axis=1)
    oof_preds = [
        "AUTRE" if float(p) < best_th else target_classes[idx]
        for p, idx in zip(oof_max, oof_top)
    ]
    eval_train_labels = sorted(set(train_labels) | set(target_classes))
    cv_f1 = round(
        float(
            f1_score(
                train_labels,
                oof_preds,
                labels=eval_train_labels,
                average="macro",
                zero_division=0,
            )
        ),
        4,
    )
    cv_acc = round(float(accuracy_score(train_labels, oof_preds)), 4)

    # Évaluation finale stricte sur test disjoint
    test_probs = full_pipe.predict_proba(test_texts)
    test_max = np.max(test_probs, axis=1)
    test_top = np.argmax(test_probs, axis=1)
    test_preds = [
        "AUTRE" if float(p) < best_th else pipe_classes[idx]
        for p, idx in zip(test_max, test_top)
    ]
    eval_test_labels = [
        lbl
        for lbl in ALL_EVAL_CLASSES
        if lbl in set(test_labels) or lbl in set(test_preds)
    ]
    test_f1 = round(
        float(
            f1_score(
                test_labels,
                test_preds,
                labels=eval_test_labels,
                average="macro",
                zero_division=0,
            )
        ),
        4,
    )
    test_acc = round(float(accuracy_score(test_labels, test_preds)), 4)
    test_brier = compute_multiclass_brier_score(test_labels, test_probs, pipe_classes)
    test_autre_fpr = compute_autre_fpr(test_labels, test_preds)
    test_cm = (
        confusion_matrix(test_labels, test_preds, labels=eval_test_labels)
        .astype(int)
        .tolist()
    )

    return {
        "pipeline": full_pipe,
        "target_classes": target_classes,
        "oof_probs": oof_probs,
        "oof_preds": oof_preds,
        "rejection_threshold": best_th,
        "cv_f1_macro": cv_f1,
        "cv_accuracy": cv_acc,
        "val_autre_fpr": val_autre_fpr,
        "test_f1_macro": test_f1,
        "test_accuracy": test_acc,
        "test_brier_score": test_brier,
        "test_autre_fpr": test_autre_fpr,
        "test_labels": eval_test_labels,
        "test_confusion_matrix": test_cm,
    }


def run_mlflow_training(
    snapshot_path: str | Path = "datasets/ci_ocr_snapshot.jsonl",
    tracking_uri: str = "sqlite:///mlflow.db",
    experiment_name: str = "DocuMind-MLOps",
    registry_dir: str | Path = "models_registry",
    oof_out_path: str | Path = "datasets/oof_classifier_preds.csv",
    min_f1_threshold: Optional[float] = None,
) -> dict[str, Any]:
    """Compare plusieurs modèles dans MLflow, applique la Quality Gate F1 et sauvegarde les artefacts calibrés."""
    import mlflow
    import mlflow.sklearn

    threshold = float(
        min_f1_threshold
        if min_f1_threshold is not None
        else os.environ.get("MIN_F1_THRESHOLD", "0.85")
    )

    records = load_snapshot_records(snapshot_path=snapshot_path)
    train_recs = [r for r in records if r["split"] == "train"]
    val_recs = [r for r in records if r["split"] == "val"]
    test_recs = [r for r in records if r["split"] == "test"]

    train_texts = [clean_ocr_text(r["text"]) for r in train_recs]
    train_labels = [str(r["label"]) for r in train_recs]
    train_groups = [str(r.get("cv_group_id") or r["vendor_ice"]) for r in train_recs]
    train_ids = [str(r["doc_id"]) for r in train_recs]

    val_texts = [clean_ocr_text(r["text"]) for r in val_recs]
    val_labels = [str(r["label"]) for r in val_recs]

    test_texts = [clean_ocr_text(r["text"]) for r in test_recs]
    test_labels = [str(r["label"]) for r in test_recs]

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    min_df = 2 if len(train_texts) >= 100 else 1
    candidates = _build_candidate_pipelines(min_df=min_df, max_df=0.92)
    leaderboard: list[dict[str, Any]] = []
    best_bundle: Optional[dict[str, Any]] = None
    best_key: Optional[tuple[float, float, float]] = None

    for model_type, (cand_pipe, params) in candidates.items():
        res = _evaluate_candidate(
            base_pipe=cand_pipe,
            train_texts=train_texts,
            train_labels=train_labels,
            train_groups=train_groups,
            val_texts=val_texts,
            val_labels=val_labels,
            test_texts=test_texts,
            test_labels=test_labels,
        )

        with mlflow.start_run(run_name=f"documind_{model_type}") as active_run:
            mlflow.log_params(
                {
                    **params,
                    "rejection_threshold": res["rejection_threshold"],
                    "train_samples": len(train_texts),
                    "val_samples": len(val_texts),
                    "test_samples": len(test_texts),
                    "word_ngram": "1-2",
                    "char_ngram": "3-5",
                }
            )
            metrics_to_log = {
                "cv_f1_macro": float(res["cv_f1_macro"]),
                "cv_accuracy": float(res["cv_accuracy"]),
                "test_f1_macro": float(res["test_f1_macro"]),
                "test_accuracy": float(res["test_accuracy"]),
                "test_brier_score": float(res["test_brier_score"]),
            }
            if res["test_autre_fpr"] is not None:
                metrics_to_log["test_autre_fpr"] = float(res["test_autre_fpr"])
            mlflow.log_metrics(metrics_to_log)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fmt = getattr(
                    mlflow.sklearn,
                    "SERIALIZATION_FORMAT_CLOUDPICKLE",
                    "cloudpickle",
                )
                try:
                    mlflow.sklearn.log_model(
                        res["pipeline"],
                        name="model",
                        serialization_format=fmt,
                        pip_requirements=["scikit-learn", "numpy"],
                    )
                except TypeError:
                    mlflow.sklearn.log_model(
                        res["pipeline"],
                        artifact_path="model",
                        serialization_format=fmt,
                        pip_requirements=["scikit-learn", "numpy"],
                    )

            run_id = active_run.info.run_id

        entry = {
            "model_type": model_type,
            "run_id": run_id,
            "cv_f1_macro": res["cv_f1_macro"],
            "test_f1_macro": res["test_f1_macro"],
            "test_brier_score": res["test_brier_score"],
            "test_autre_fpr": res["test_autre_fpr"],
            "rejection_threshold": res["rejection_threshold"],
        }
        leaderboard.append(entry)

        rank_key = (
            float(res["test_f1_macro"]),
            float(res["cv_f1_macro"]),
            -float(res["test_brier_score"]),
        )
        if best_key is None or rank_key > best_key:
            best_key = rank_key
            best_bundle = {**res, "model_type": model_type, "run_id": run_id}

    assert best_bundle is not None
    champion_f1 = min(
        float(best_bundle["test_f1_macro"]), float(best_bundle["cv_f1_macro"])
    )
    enforce_f1_quality_gate(champion_f1, min_f1_threshold=threshold)

    safe_reg = _validate_safe_path(registry_dir)
    safe_reg.mkdir(parents=True, exist_ok=True)
    safe_oof = _validate_safe_path(oof_out_path)

    export_oof_predictions(
        out_path=safe_oof,
        doc_ids=train_ids,
        true_labels=train_labels,
        pred_labels=best_bundle["oof_preds"],
        probs=best_bundle["oof_probs"],
        classes=best_bundle["target_classes"],
    )

    # Encapsule le pipeline gagnant dans DocumentClassifier pour compatibilité totale avec FastAPI
    champion_clf = DocumentClassifier(
        rejection_threshold=float(best_bundle["rejection_threshold"])
    )
    champion_clf.pipeline = best_bundle["pipeline"]
    champion_clf._is_fitted = True
    champion_clf.model_version = f"clf-mlflow-{best_bundle['model_type'].lower()}"
    unique_train_labels = sorted(Counter(train_labels).keys())
    train_cm = (
        confusion_matrix(
            train_labels, best_bundle["oof_preds"], labels=unique_train_labels
        )
        .astype(int)
        .tolist()
    )
    champion_clf.last_report = ClassifierTrainingReport(
        model_version=champion_clf.model_version,
        train_samples=len(train_texts),
        hitl_samples=0,
        cv_f1_macro=float(best_bundle["cv_f1_macro"]),
        cv_accuracy=float(best_bundle["cv_accuracy"]),
        labels=unique_train_labels,
        confusion_matrix=train_cm,
        trained_at=datetime.now(timezone.utc).isoformat(),
        rejection_threshold=float(best_bundle["rejection_threshold"]),
        brier_score=float(best_bundle["test_brier_score"]),
        autre_fpr=best_bundle["val_autre_fpr"],
        calibration_split="val",
        test_f1_macro=float(best_bundle["test_f1_macro"]),
        test_accuracy=float(best_bundle["test_accuracy"]),
        test_brier_score=float(best_bundle["test_brier_score"]),
        test_autre_fpr=best_bundle["test_autre_fpr"],
        test_labels=best_bundle["test_labels"],
        test_confusion_matrix=best_bundle["test_confusion_matrix"],
    )
    clf_pkl_path = safe_reg / "document_classifier_latest.pkl"
    champion_clf.save(clf_pkl_path)

    stage2_report = run_stage2_calibration(
        oof_csv=safe_oof,
        out_dir=safe_reg,
        report_out=safe_reg / "stage2_calibration_report.json",
        save_models=True,
    )

    return {
        "experiment_name": experiment_name,
        "tracking_uri": tracking_uri,
        "min_f1_threshold": threshold,
        "champion": {
            "model_type": best_bundle["model_type"],
            "model_version": champion_clf.model_version,
            "run_id": best_bundle["run_id"],
            "cv_f1_macro": best_bundle["cv_f1_macro"],
            "test_f1_macro": best_bundle["test_f1_macro"],
            "test_brier_score": best_bundle["test_brier_score"],
            "rejection_threshold": best_bundle["rejection_threshold"],
            "saved_model_path": str(clf_pkl_path),
        },
        "leaderboard": leaderboard,
        "stage2_summary": {
            "stp_roc_auc": stage2_report["stp_calibration"]["roc_auc"],
            "fraud_recall_at_fpr_5pct": stage2_report["fraud_evaluation"][
                "temporal_split_metrics"
            ]["recall_at_fpr_5pct"],
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Continuous Training MLflow pour DocuMind AI."
    )
    parser.add_argument("--snapshot", default="datasets/ci_ocr_snapshot.jsonl")
    parser.add_argument(
        "--export-snapshot-from",
        default=None,
        help="Exporte le snapshot depuis manifest.csv.",
    )
    parser.add_argument("--target-docs", type=int, default=180)
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--experiment", default="DocuMind-MLOps")
    parser.add_argument("--registry-dir", default="models_registry")
    parser.add_argument("--oof-out", default="datasets/oof_classifier_preds.csv")
    parser.add_argument("--min-f1", type=float, default=None)
    args = parser.parse_args(argv)

    if args.export_snapshot_from:
        snap = export_ci_ocr_snapshot(
            manifest_path=args.export_snapshot_from,
            out_jsonl=args.snapshot,
            target_docs=args.target_docs,
        )
        print(f"Snapshot CI généré : {snap} ({snap.stat().st_size / 1024.0:.1f} Ko)")

    summary = run_mlflow_training(
        snapshot_path=args.snapshot,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment,
        registry_dir=args.registry_dir,
        oof_out_path=args.oof_out,
        min_f1_threshold=args.min_f1,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
