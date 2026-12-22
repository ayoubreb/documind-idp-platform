"""Étape 3 du pipeline IA : Classifieur Hybride (TF-IDF Mots + Sous-mots Caractères + Calibration Platt & Versioning)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import re
import tempfile
import warnings
from collections import Counter
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline

DOC_CLASSES = ("FACTURE", "BON_COMMANDE", "RIB", "ATTESTATION")
ALL_EVAL_CLASSES = (*DOC_CLASSES, "AUTRE")
DEFAULT_C_GRID: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0)

# Corpus d'amorçage enrichi multilingue (FR/EN) et tolérant au bruit OCR
BOOTSTRAP_CORPUS: list[tuple[str, str]] = [
    (
        "FACTURE N° FAC-2026-001 Date d'émission Échéance Total HT TVA 20% Net à payer TTC Réf. Commande PO-2026 IBAN",
        "FACTURE",
    ),
    (
        "FACTURE FOURNISSEUR Montant Hors Taxes Montant TVA Total TTC Règlement à 30 jours ICE 001548792000045",
        "FACTURE",
    ),
    (
        "Facture commerciale Désignation Quantité Prix unitaire HT Montant HT Total TTC MAD Pénalités de retard",
        "FACTURE",
    ),
    (
        "FACTURE N° INV-8842 Client Doit Prestations de conseil informatique Base HT Taxe sur la valeur ajoutée Net à payer",
        "FACTURE",
    ),
    (
        "Facture d'avoir / Facture définitive Numéro de facture Date d'échéance Montant TTC en dirhams Référence PO",
        "FACTURE",
    ),
    (
        "FACTURE PROFORMA / FACTURE N° F-2026-192 Fournisseur SIRET Total HT TVA 10% Total TTC Coordonnées bancaires",
        "FACTURE",
    ),
    (
        "Facture mensuelle maintenance industrielle Total Hors Taxe Taux TVA 20% Montant TVA Net à régler TTC",
        "FACTURE",
    ),
    (
        "FACTURE N° 2026/0459 Livraison marchandises Réf Bon de commande PO-2026-0142 Total HT TVA TTC",
        "FACTURE",
    ),
    (
        "COMMERCIAL INVOICE Invoice No INV-2026-991 Bill To Due Date Subtotal VAT 20% Total Amount Due EUR IBAN",
        "FACTURE",
    ),
    (
        "FACTURE D'ACOMPTE N° FA-2026-077 Montant acompte HT TVA collectée Net à payer par virement sous 30 jours",
        "FACTURE",
    ),
    (
        "FACTURE COMMERCIALE Facture N° Date d'émission Date d'échéance Net à payer TTC TVA 20% Total HT Fournisseur",
        "FACTURE",
    ),
    (
        "Facture client N° FAC-2026 Échéance de règlement Net à payer TTC Montant TVA Prestations facturées",
        "FACTURE",
    ),
    (
        "BON DE COMMANDE N° PO-2026-0142 Acheteur Fournisseur Date de livraison souhaitée Conditions de livraison Montant TTC",
        "BON_COMMANDE",
    ),
    (
        "BON DE COMMANDE ACHAT Commande N° BC-2026-098 Adresse de facturation Adresse de livraison Total commande HT TTC",
        "BON_COMMANDE",
    ),
    (
        "Purchase Order / Bon de Commande N° PO-2026-0145 Donneur d'ordre Fournisseur agréé Délai de livraison",
        "BON_COMMANDE",
    ),
    (
        "COMMANDE FOURNISSEUR Référence PO Date de commande Articles commandés Quantité commandée Engagement budgétaire",
        "BON_COMMANDE",
    ),
    (
        "Bon de commande signé Direction des Achats Validation commande Livraison prévue sur site Montant engagé TTC",
        "BON_COMMANDE",
    ),
    (
        "BON DE COMMANDE N° PO-2026-0210 Acheteur DocuMind Corp Fournisseur Désignation des prestations Total HT TVA TTC",
        "BON_COMMANDE",
    ),
    (
        "Ordre d'achat / Bon de commande officiel Référence commande Date livraison Conditions générales d'achat",
        "BON_COMMANDE",
    ),
    (
        "BON DE COMMANDE Marché cadre N° PO-2026-0311 Quantité Prix unitaire Montant total commandé TTC",
        "BON_COMMANDE",
    ),
    (
        "PURCHASE ORDER PO Number PO-2026-774 Buyer Vendor Expected Delivery Date Ship To Order Total EUR",
        "BON_COMMANDE",
    ),
    (
        "Demande d'approvisionnement confirmée Bon de Commande N° BC-4410 Réception attendue Prix convenu HT TTC",
        "BON_COMMANDE",
    ),
    (
        "RELEVÉ D'IDENTITÉ BANCAIRE RIB Titulaire du compte Domiciliation Code Banque Code Guichet Clé RIB IBAN BIC SWIFT",
        "RIB",
    ),
    (
        "RELEVE D'IDENTITE BANCAIRE Attijariwafa Bank Banque Populaire IBAN MA64 Code BIC / SWIFT Titulaire du compte",
        "RIB",
    ),
    (
        "RIB / Coordonnées Bancaires Domiciliation agence Numéro de compte Clé RIB Identifiant international IBAN BIC",
        "RIB",
    ),
    (
        "Relevé d'Identité Bancaire BNP Paribas Société Générale IBAN FR76 Code SWIFT BIC Titulaire Compte courant",
        "RIB",
    ),
    (
        "ATTESTATION DE RIB Certificat d'identité bancaire Domiciliation Titulaire du compte IBAN Clé RIB Devise MAD EUR",
        "RIB",
    ),
    (
        "Coordonnées de virement bancaire Relevé d'identité bancaire Banque Agence IBAN Code BIC Clé RIB",
        "RIB",
    ),
    (
        "RIB Bancaire Entreprise Titulaire Domiciliation Code établissement Numéro de compte IBAN SWIFT",
        "RIB",
    ),
    (
        "Relevé Identité Bancaire BMCE Bank of Africa CIH Bank IBAN MA64 BIC Titulaire Clé RIB 24 chiffres",
        "RIB",
    ),
    (
        "BANK ACCOUNT DETAILS IBAN BIC SWIFT Account Holder Bank Name Branch Domiciliation Currency",
        "RIB",
    ),
    (
        "Fiche d'identité bancaire RIB officiel 24 chiffres Code banque Code ville Numéro de compte Clé RIB IBAN",
        "RIB",
    ),
    (
        "ATTESTATION DE RÉGULARITÉ FISCALE Direction Générale des Impôts Certificat N° Valable jusqu'au En règle de ses obligations",
        "ATTESTATION",
    ),
    (
        "ATTESTATION DE VIGILANCE CNSS Caisse Nationale de Sécurité Sociale Déclaration des salaires Date d'expiration",
        "ATTESTATION",
    ),
    (
        "ATTESTATION URSSAF de fourniture des déclarations sociales et de paiement des cotisations Date de fin de validité",
        "ATTESTATION",
    ),
    (
        "CERTIFICAT DE RÉGULARITÉ FISCALE ET SOCIALE Délivré à la société ICE Valide du au Autorité émettrice",
        "ATTESTATION",
    ),
    (
        "Attestation fiscale annuelle Administration fiscale Certifie que l'entreprise est à jour Date de délivrance Expiration",
        "ATTESTATION",
    ),
    (
        "ATTESTATION D'ASSURANCE RESPONSABILITÉ CIVILE PROFESSIONNELLE Police N° Période de validité Valable jusqu'au",
        "ATTESTATION",
    ),
    (
        "Certificat de conformité sociale CNSS / DGI Numéro d'attestation Date d'émission Date limite de validité",
        "ATTESTATION",
    ),
    (
        "ATTESTATION LÉGALE DE RÉGULARITÉ Marchés publics Certificat N° Organisme émetteur Date d'expiration",
        "ATTESTATION",
    ),
    (
        "TAX CLEARANCE CERTIFICATE Certificat de conformité fiscale Valid until Issuing Authority Tax ID ICE",
        "ATTESTATION",
    ),
    (
        "Attestation d'affiliation et de régularité CNSS Délivrée le Expire le Employeur en situation régulière",
        "ATTESTATION",
    ),
]


def clean_ocr_text(text: str) -> str:
    """Normalise le texte OCR avant vectorisation hybride."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    return cleaned


def _validate_safe_path(
    path: Path | str,
    allowed_roots: Optional[Sequence[Path]] = None,
) -> Path:
    """Valide et résout un chemin pour bloquer tout Path Traversal (CWE-22)."""
    raw = Path(path)
    if ".." in raw.parts:
        raise ValueError(f"Chemin refusé (segment '..' non autorisé) : {path}")

    resolved = raw.resolve()
    if allowed_roots is not None:
        roots = [Path(r).resolve() for r in allowed_roots]
    else:
        repo_root = Path(__file__).resolve().parent.parent
        roots = [
            Path.cwd().resolve(),
            repo_root,
            Path(tempfile.gettempdir()).resolve(),
        ]
        for env_key in ("MODEL_DIR", "UPLOAD_DIR"):
            env_val = os.environ.get(env_key)
            if env_val:
                roots.append(Path(env_val).resolve())

    if not any(resolved.is_relative_to(root) for root in roots):
        raise ValueError(f"Chemin hors des racines autorisées : {resolved}")
    return resolved


def compute_multiclass_brier_score(
    y_true: Sequence[str],
    proba_matrix: np.ndarray,
    classes: Sequence[str],
) -> float:
    """Calcule le Brier Score multiclasse moyen sur les échantillons appartenant aux classes cibles."""
    class_to_idx = {str(c): idx for idx, c in enumerate(classes)}
    valid_rows: list[int] = []
    targets: list[int] = []
    for i, lbl in enumerate(y_true):
        if lbl in class_to_idx:
            valid_rows.append(i)
            targets.append(class_to_idx[lbl])
    if not valid_rows:
        return 0.0
    probs_sub = np.asarray(proba_matrix[valid_rows], dtype=np.float64)
    one_hot = np.zeros_like(probs_sub)
    for row_pos, cls_idx in enumerate(targets):
        one_hot[row_pos, cls_idx] = 1.0
    return round(float(np.mean(np.sum((probs_sub - one_hot) ** 2, axis=1))), 4)


def compute_autre_fpr(y_true: Sequence[str], y_pred: Sequence[str]) -> Optional[float]:
    """Taux de faux positifs sur AUTRE : part des vrais AUTRE acceptés à tort comme classe métier."""
    autre_indices = [i for i, lbl in enumerate(y_true) if lbl == "AUTRE"]
    if not autre_indices:
        return None
    fp = sum(1 for i in autre_indices if y_pred[i] != "AUTRE")
    return round(fp / len(autre_indices), 4)


@dataclass
class ClassificationResult:
    doc_type: str
    confidence: float
    probabilities: dict[str, float]
    classifier_name: str = "hybrid-word-char-logreg"
    model_version: str = "clf-bootstrap-v2.0"


@dataclass
class ClassifierTrainingReport:
    model_version: str
    train_samples: int
    hitl_samples: int
    cv_f1_macro: float
    cv_accuracy: float
    labels: list[str] = field(default_factory=list)
    confusion_matrix: list[list[int]] = field(default_factory=list)
    trained_at: str = ""
    best_c: float = 1.0
    rejection_threshold: float = 0.60
    brier_score: Optional[float] = None
    autre_fpr: Optional[float] = None
    calibration_split: str = "oof"
    test_f1_macro: Optional[float] = None
    test_accuracy: Optional[float] = None
    test_brier_score: Optional[float] = None
    test_autre_fpr: Optional[float] = None
    test_labels: list[str] = field(default_factory=list)
    test_confusion_matrix: list[list[int]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "train_samples": self.train_samples,
            "hitl_samples": self.hitl_samples,
            "cv_f1_macro": self.cv_f1_macro,
            "cv_accuracy": self.cv_accuracy,
            "labels": self.labels,
            "confusion_matrix": self.confusion_matrix,
            "trained_at": self.trained_at,
            "best_c": self.best_c,
            "rejection_threshold": self.rejection_threshold,
            "brier_score": self.brier_score,
            "autre_fpr": self.autre_fpr,
            "calibration_split": self.calibration_split,
            "test_f1_macro": self.test_f1_macro,
            "test_accuracy": self.test_accuracy,
            "test_brier_score": self.test_brier_score,
            "test_autre_fpr": self.test_autre_fpr,
            "test_labels": self.test_labels,
            "test_confusion_matrix": self.test_confusion_matrix,
        }


class DocumentClassifier:
    """Classifieur Hybride (TF-IDF Mots 1-2g + Sous-mots char_wb 3-5g + LogisticRegression calibrée Platt)."""

    def _build_pipeline(
        self,
        min_class_count: int = 10,
        c_value: float = 1.0,
        min_df: int = 1,
        max_df: float = 1.0,
    ) -> Pipeline:
        features = FeatureUnion(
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
        base_lr = LogisticRegression(
            C=c_value,
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        )
        if min_class_count >= 3:
            clf: Any = CalibratedClassifierCV(
                estimator=base_lr,
                cv=min(4, min_class_count),
                method="sigmoid",
            )
        else:
            clf = base_lr

        return Pipeline([("features", features), ("clf", clf)])

    def __init__(self, rejection_threshold: float = 0.60, c_value: float = 1.0) -> None:
        self.rejection_threshold = rejection_threshold
        self.c_value = c_value
        self.pipeline = self._build_pipeline(c_value=c_value)
        self._is_fitted = False
        self.model_version = "clf-bootstrap-v2.0"
        self.last_report: Optional[ClassifierTrainingReport] = None

    def fit(
        self,
        texts: list[str],
        labels: list[str],
        sample_weights: Optional[list[float]] = None,
        model_version: Optional[str] = None,
        hitl_count: int = 0,
        c_value: Optional[float] = None,
    ) -> "DocumentClassifier":
        """Ajuste le pipeline uniquement sur les classes métier cibles (AUTRE est gérée par rejet)."""
        effective_c = float(c_value if c_value is not None else self.c_value)
        self.c_value = effective_c

        cleaned_pairs = [
            (
                clean_ocr_text(t),
                lbl,
                float(sample_weights[i]) if sample_weights is not None else 1.0,
            )
            for i, (t, lbl) in enumerate(zip(texts, labels))
            if lbl != "AUTRE"
        ]
        if not cleaned_pairs:
            cleaned_pairs = [
                (clean_ocr_text(t), lbl, 1.0) for t, lbl in BOOTSTRAP_CORPUS
            ]

        cleaned = [p[0] for p in cleaned_pairs]
        target_labels = [p[1] for p in cleaned_pairs]
        target_weights = [p[2] for p in cleaned_pairs]

        counts = Counter(target_labels)
        min_count = min(counts.values()) if counts else 1
        min_df = 2 if len(cleaned) >= 120 else 1
        max_df = 0.92 if len(cleaned) >= 120 else 1.0
        self.pipeline = self._build_pipeline(
            min_class_count=min_count,
            c_value=effective_c,
            min_df=min_df,
            max_df=max_df,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if sample_weights is not None and len(sample_weights) == len(texts):
                try:
                    self.pipeline.fit(
                        cleaned,
                        target_labels,
                        clf__sample_weight=np.array(target_weights, dtype=np.float64),
                    )
                except TypeError:
                    self.pipeline.fit(cleaned, target_labels)
            else:
                self.pipeline.fit(cleaned, target_labels)

        self._is_fitted = True
        if model_version:
            self.model_version = model_version
        self.last_report = ClassifierTrainingReport(
            model_version=self.model_version,
            train_samples=len(cleaned),
            hitl_samples=hitl_count,
            cv_f1_macro=1.0,
            cv_accuracy=1.0,
            labels=sorted(counts.keys()),
            trained_at=datetime.now(timezone.utc).isoformat(),
            best_c=effective_c,
            rejection_threshold=self.rejection_threshold,
        )
        return self

    def calibrate_rejection_threshold(
        self,
        cal_probs: np.ndarray,
        cal_classes: Sequence[str],
        cal_true_labels: Sequence[str],
        max_autre_fpr: float = 0.15,
    ) -> tuple[float, float, Optional[float]]:
        """Calibre `rejection_threshold` strictement sur val ou OOF (jamais sur test)."""
        if len(cal_true_labels) == 0 or cal_probs.size == 0:
            return self.rejection_threshold, 0.0, None

        max_confs = np.max(cal_probs, axis=1)
        raw_top_classes = [
            str(cal_classes[idx]) for idx in np.argmax(cal_probs, axis=1)
        ]
        eval_labels = sorted(set(cal_true_labels) | set(cal_classes))
        candidates = [round(x, 2) for x in np.linspace(0.35, 0.90, 23)]

        best_eligible: Optional[tuple[float, float, float]] = None  # (f1, -fpr, th)
        best_fallback: tuple[float, float, float] = (
            -1.0,
            -1.0,
            self.rejection_threshold,
        )

        for th in candidates:
            preds = [
                "AUTRE" if float(conf) < th else top_cls
                for conf, top_cls in zip(max_confs, raw_top_classes)
            ]
            f1m = float(
                f1_score(
                    cal_true_labels,
                    preds,
                    labels=eval_labels,
                    average="macro",
                    zero_division=0,
                )
            )
            fpr = compute_autre_fpr(cal_true_labels, preds)
            fpr_val = fpr if fpr is not None else 0.0
            key = (f1m, -fpr_val, float(th))
            if key > best_fallback:
                best_fallback = key
            if fpr is None or fpr <= max_autre_fpr:
                if best_eligible is None or key > best_eligible:
                    best_eligible = key

        chosen = best_eligible if best_eligible is not None else best_fallback
        best_th = round(float(chosen[2]), 2)
        final_preds = [
            "AUTRE" if float(conf) < best_th else top_cls
            for conf, top_cls in zip(max_confs, raw_top_classes)
        ]
        self.rejection_threshold = best_th
        return (
            best_th,
            round(float(chosen[0]), 4),
            compute_autre_fpr(cal_true_labels, final_preds),
        )

    def _run_cv_for_c(
        self,
        cleaned: list[str],
        labels: list[str],
        weights: np.ndarray,
        groups: Optional[list[str]],
        c_value: float,
    ) -> tuple[np.ndarray, list[str], float, float, float]:
        """Exécute une CV stricte (StratifiedGroupKFold si groups fourni) avec TF-IDF ajusté dans chaque pli."""
        x_arr = np.array(cleaned, dtype=object)
        y_arr = np.array(labels, dtype=object)
        target_classes = sorted({lbl for lbl in labels if lbl != "AUTRE"})

        if groups is not None and len(set(groups)) >= 2:
            g_arr = np.array(groups, dtype=object)
            n_splits = min(5, len(set(groups)))
            splitter = StratifiedGroupKFold(
                n_splits=n_splits, shuffle=True, random_state=42
            )
            split_iter = list(splitter.split(x_arr, y_arr, g_arr))
        else:
            counts = Counter(labels)
            min_count = min(counts.values()) if counts else 1
            n_splits = min(4, max(2, min_count))
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            split_iter = list(splitter.split(x_arr, y_arr))

        oof_probs = np.zeros((len(cleaned), len(target_classes)), dtype=np.float64)
        min_df = 2 if len(cleaned) >= 120 else 1
        max_df = 0.92 if len(cleaned) >= 120 else 1.0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for train_idx, val_idx in split_iter:
                # Les classes cibles forment la frontière de décision ; AUTRE reste évaluée OOF
                in_dist_mask = [idx for idx in train_idx if y_arr[idx] != "AUTRE"]
                if not in_dist_mask:
                    in_dist_mask = list(train_idx)

                fold_labels = y_arr[in_dist_mask].tolist()
                fold_counts = Counter(fold_labels)
                fold_pipe = self._build_pipeline(
                    min_class_count=min(fold_counts.values()),
                    c_value=c_value,
                    min_df=min_df,
                    max_df=max_df,
                )
                try:
                    fold_pipe.fit(
                        x_arr[in_dist_mask].tolist(),
                        fold_labels,
                        clf__sample_weight=weights[in_dist_mask],
                    )
                except TypeError:
                    fold_pipe.fit(x_arr[in_dist_mask].tolist(), fold_labels)

                fold_cls = [str(c) for c in fold_pipe.classes_]
                fold_p = fold_pipe.predict_proba(x_arr[val_idx].tolist())
                col_map = {cls: pos for pos, cls in enumerate(fold_cls)}
                for j, target_cls in enumerate(target_classes):
                    if target_cls in col_map:
                        oof_probs[val_idx, j] = fold_p[:, col_map[target_cls]]

        max_p = np.max(oof_probs, axis=1)
        top_idx = np.argmax(oof_probs, axis=1)
        use_rejection = "AUTRE" in labels
        oof_preds = [
            (
                "AUTRE"
                if (use_rejection and float(p) < self.rejection_threshold)
                else target_classes[idx]
            )
            for p, idx in zip(max_p, top_idx)
        ]
        eval_labels = sorted(set(labels))
        f1m = round(
            float(
                f1_score(
                    labels,
                    oof_preds,
                    labels=eval_labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            4,
        )
        acc = round(float(accuracy_score(labels, oof_preds)), 4)
        brier = compute_multiclass_brier_score(labels, oof_probs, target_classes)
        return oof_probs, target_classes, f1m, acc, brier

    def evaluate_and_fit(
        self,
        texts: list[str],
        labels: list[str],
        sample_weights: Optional[list[float]] = None,
        model_version: str = "clf-hitl-v2.1",
        hitl_count: int = 0,
        groups: Optional[list[str]] = None,
        c_grid: Optional[Sequence[float]] = None,
        val_texts: Optional[list[str]] = None,
        val_labels: Optional[list[str]] = None,
        calibrate_threshold_with_autre: bool = False,
        oof_export_path: Optional[str | Path] = None,
        doc_ids: Optional[list[str]] = None,
    ) -> ClassifierTrainingReport:
        """Exécute une CV stricte (StratifiedGroupKFold si groups fourni), tune C, calibre le seuil et ajuste le modèle final."""
        cleaned = [clean_ocr_text(t) for t in texts]
        counts = Counter(labels)
        min_count = min(counts.values()) if counts else 1
        unique_labels = sorted(counts.keys())

        w_arr = (
            np.array(sample_weights, dtype=np.float64)
            if (sample_weights is not None and len(sample_weights) == len(cleaned))
            else np.ones(len(cleaned), dtype=np.float64)
        )

        best_c = float(self.c_value)
        cv_f1 = 1.0
        cv_acc = 1.0
        brier = 0.0
        cm_list: list[list[int]] = []
        best_oof_probs = np.empty((0, 0), dtype=np.float64)
        target_classes: list[str] = sorted({lbl for lbl in labels if lbl != "AUTRE"})

        if min_count >= 2 and len(unique_labels) >= 2:
            candidates = tuple(c_grid) if c_grid is not None else (self.c_value,)
            best_score: Optional[tuple[float, float]] = None
            for cand_c in candidates:
                oof_p, cls_list, f1m, acc, br = self._run_cv_for_c(
                    cleaned=cleaned,
                    labels=labels,
                    weights=w_arr,
                    groups=groups,
                    c_value=float(cand_c),
                )
                score_key = (f1m, -br)
                if best_score is None or score_key > best_score:
                    best_score = score_key
                    best_c = float(cand_c)
                    best_oof_probs = oof_p
                    target_classes = cls_list
                    cv_f1 = f1m
                    cv_acc = acc
                    brier = br

        # Fit final sur train avec meilleur C
        self.fit(
            texts=cleaned,
            labels=labels,
            sample_weights=sample_weights,
            model_version=model_version,
            hitl_count=hitl_count,
            c_value=best_c,
        )

        cal_split_used = "fixed"
        autre_fpr: Optional[float] = None

        # Calibration stricte du rejection_threshold sur val (prioritaire) ou OOF train — jamais sur test
        if val_texts is not None and val_labels is not None and len(val_texts) > 0:
            val_cleaned = [clean_ocr_text(t) for t in val_texts]
            val_probs = self.pipeline.predict_proba(val_cleaned)
            val_classes = [str(c) for c in self.pipeline.classes_]
            if calibrate_threshold_with_autre or "AUTRE" in val_labels:
                _, _, autre_fpr = self.calibrate_rejection_threshold(
                    cal_probs=val_probs,
                    cal_classes=val_classes,
                    cal_true_labels=val_labels,
                )
                cal_split_used = "val"
            brier = compute_multiclass_brier_score(val_labels, val_probs, val_classes)
        elif best_oof_probs.size > 0 and (
            calibrate_threshold_with_autre or "AUTRE" in labels
        ):
            _, _, autre_fpr = self.calibrate_rejection_threshold(
                cal_probs=best_oof_probs,
                cal_classes=target_classes,
                cal_true_labels=labels,
            )
            cal_split_used = "oof"

        if best_oof_probs.size > 0:
            oof_max = np.max(best_oof_probs, axis=1)
            oof_idx = np.argmax(best_oof_probs, axis=1)
            use_rejection = calibrate_threshold_with_autre or ("AUTRE" in labels)
            oof_preds = [
                (
                    "AUTRE"
                    if (use_rejection and float(p) < self.rejection_threshold)
                    else target_classes[idx]
                )
                for p, idx in zip(oof_max, oof_idx)
            ]
            eval_labels = sorted(set(labels) | set(target_classes))
            cv_f1 = round(
                float(
                    f1_score(
                        labels,
                        oof_preds,
                        labels=eval_labels,
                        average="macro",
                        zero_division=0,
                    )
                ),
                4,
            )
            cv_acc = round(float(accuracy_score(labels, oof_preds)), 4)
            if autre_fpr is None:
                autre_fpr = compute_autre_fpr(labels, oof_preds)
            cm = confusion_matrix(labels, oof_preds, labels=unique_labels)
            cm_list = cm.astype(int).tolist()

            if oof_export_path is not None:
                export_oof_predictions(
                    out_path=oof_export_path,
                    doc_ids=doc_ids or [f"doc_{i:05d}" for i in range(len(labels))],
                    true_labels=labels,
                    pred_labels=oof_preds,
                    probs=best_oof_probs,
                    classes=target_classes,
                )

        report = ClassifierTrainingReport(
            model_version=model_version,
            train_samples=len(cleaned),
            hitl_samples=hitl_count,
            cv_f1_macro=cv_f1,
            cv_accuracy=cv_acc,
            labels=unique_labels,
            confusion_matrix=cm_list,
            trained_at=datetime.now(timezone.utc).isoformat(),
            best_c=best_c,
            rejection_threshold=self.rejection_threshold,
            brier_score=brier,
            autre_fpr=autre_fpr,
            calibration_split=cal_split_used,
        )
        self.last_report = report
        return report

    def evaluate_on_test(
        self,
        test_texts: list[str],
        test_labels: list[str],
    ) -> dict[str, Any]:
        """Évalue le classifieur figé sur un split test strictement disjoint."""
        self.ensure_fitted()
        cleaned = [clean_ocr_text(t) for t in test_texts]
        raw_probs = self.pipeline.predict_proba(cleaned)
        classes = [str(c) for c in self.pipeline.classes_]
        preds = [self.predict(t).doc_type for t in cleaned]

        eval_labels = [
            lbl
            for lbl in ALL_EVAL_CLASSES
            if lbl in set(test_labels) or lbl in set(preds)
        ]
        f1m = round(
            float(
                f1_score(
                    test_labels,
                    preds,
                    labels=eval_labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            4,
        )
        acc = round(float(accuracy_score(test_labels, preds)), 4)
        brier = compute_multiclass_brier_score(test_labels, raw_probs, classes)
        autre_fpr = compute_autre_fpr(test_labels, preds)
        cm = (
            confusion_matrix(test_labels, preds, labels=eval_labels)
            .astype(int)
            .tolist()
        )

        if self.last_report is not None:
            self.last_report.test_f1_macro = f1m
            self.last_report.test_accuracy = acc
            self.last_report.test_brier_score = brier
            self.last_report.test_autre_fpr = autre_fpr
            self.last_report.test_labels = eval_labels
            self.last_report.test_confusion_matrix = cm

        return {
            "test_f1_macro": f1m,
            "test_accuracy": acc,
            "test_brier_score": brier,
            "test_autre_fpr": autre_fpr,
            "labels": eval_labels,
            "confusion_matrix": cm,
        }

    def ensure_fitted(self) -> None:
        if not self._is_fitted:
            texts = [t for t, _ in BOOTSTRAP_CORPUS]
            labels = [lbl for _, lbl in BOOTSTRAP_CORPUS]
            self.evaluate_and_fit(
                texts=texts,
                labels=labels,
                model_version="clf-bootstrap-v2.0",
                hitl_count=0,
            )

    def predict(self, text: str) -> ClassificationResult:
        """Prédit la classe documentaire ; étiquette AUTRE si max(proba) < rejection_threshold (Section 6.2)."""
        self.ensure_fitted()
        cleaned = clean_ocr_text(text)
        if len(cleaned) < 10:
            return ClassificationResult(
                doc_type="AUTRE",
                confidence=0.0,
                probabilities={c: 0.0 for c in DOC_CLASSES},
                model_version=self.model_version,
            )

        probas = self.pipeline.predict_proba([cleaned])[0]
        classes = list(self.pipeline.classes_)
        proba_map = {str(cls): round(float(p), 4) for cls, p in zip(classes, probas)}
        best_cls = max(proba_map, key=proba_map.get)  # type: ignore[arg-type]
        best_conf = proba_map[best_cls]

        if best_conf < self.rejection_threshold:
            return ClassificationResult(
                doc_type="AUTRE",
                confidence=best_conf,
                probabilities=proba_map,
                model_version=self.model_version,
            )

        return ClassificationResult(
            doc_type=best_cls,
            confidence=best_conf,
            probabilities=proba_map,
            model_version=self.model_version,
        )

    def save(self, path: str | Path) -> None:
        self.ensure_fitted()
        target = _validate_safe_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pipeline": self.pipeline,
            "model_version": self.model_version,
            "rejection_threshold": self.rejection_threshold,
            "c_value": self.c_value,
            "report": self.last_report.to_dict() if self.last_report else None,
        }
        with target.open("wb") as fh:
            pickle.dump(payload, fh)
        if self.last_report is not None:
            manifest_path = _validate_safe_path(target.with_suffix(".json"))
            manifest_path.write_text(
                json.dumps(self.last_report.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def load(self, path: str | Path) -> "DocumentClassifier":
        safe_path = _validate_safe_path(path)
        with safe_path.open("rb") as fh:
            loaded = pickle.load(fh)
        if isinstance(loaded, dict) and "pipeline" in loaded:
            self.pipeline = loaded["pipeline"]
            self.model_version = str(loaded.get("model_version", "clf-loaded"))
            if "rejection_threshold" in loaded:
                self.rejection_threshold = float(loaded["rejection_threshold"])
            if "c_value" in loaded:
                self.c_value = float(loaded["c_value"])
            rep = loaded.get("report")
            if isinstance(rep, dict):
                valid_keys = {f.name for f in fields(ClassifierTrainingReport)}
                filtered = {k: v for k, v in rep.items() if k in valid_keys}
                self.last_report = ClassifierTrainingReport(**filtered)
        else:
            self.pipeline = loaded
        self._is_fitted = True
        return self


def export_oof_predictions(
    out_path: str | Path,
    doc_ids: Sequence[str],
    true_labels: Sequence[str],
    pred_labels: Sequence[str],
    probs: np.ndarray,
    classes: Sequence[str],
) -> Path:
    """Exporte les prédictions OOF (probabilités par classe, confiance max, vérité terrain, doc_id) en CSV."""
    target = _validate_safe_path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    prob_cols = [f"prob_{cls}" for cls in classes]
    fieldnames = ["doc_id", "true_label", "pred_label", "confidence_max", *prob_cols]

    with target.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for idx, (doc_id, t_lbl, p_lbl) in enumerate(
            zip(doc_ids, true_labels, pred_labels)
        ):
            row_p = probs[idx]
            row: dict[str, Any] = {
                "doc_id": doc_id,
                "true_label": t_lbl,
                "pred_label": p_lbl,
                "confidence_max": round(float(np.max(row_p)), 6),
            }
            for j, col in enumerate(prob_cols):
                row[col] = round(float(row_p[j]), 6)
            writer.writerow(row)
    return target


def train_from_manifest(
    manifest_path: str | Path = "datasets/manifest.csv",
    oof_out_path: str | Path = "datasets/oof_classifier_preds.csv",
    model_out_path: Optional[str | Path] = None,
    c_grid: Sequence[float] = DEFAULT_C_GRID,
) -> tuple[DocumentClassifier, ClassifierTrainingReport, dict[str, Any]]:
    """Charge un manifeste CSV généré par `build_doc_dataset.py`, entraîne en CV groupée, calibre sur val et évalue sur test."""
    m_path = _validate_safe_path(manifest_path)

    def _read_txt(rel_or_abs: str) -> str:
        p = Path(rel_or_abs)
        if p.is_absolute():
            safe_p = _validate_safe_path(p)
            if not safe_p.exists():
                raise FileNotFoundError(f"Texte OCR introuvable : {safe_p}")
            return safe_p.read_text(encoding="utf-8")
        if p.exists():
            return _validate_safe_path(p).read_text(encoding="utf-8")
        for parent in m_path.parents:
            cand = parent / p
            if cand.exists():
                return _validate_safe_path(cand).read_text(encoding="utf-8")
        raise FileNotFoundError(
            f"Texte OCR introuvable pour '{rel_or_abs}' depuis '{m_path}'"
        )

    train_rows: list[dict[str, str]] = []
    val_rows: list[dict[str, str]] = []
    test_rows: list[dict[str, str]] = []

    with m_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            sp = row["split"].strip().lower()
            if sp == "train":
                train_rows.append(row)
            elif sp == "val":
                val_rows.append(row)
            elif sp == "test":
                test_rows.append(row)

    # Assertions anti-fuite strictes entre splits
    for a_name, a_rows, b_name, b_rows in (
        ("train", train_rows, "val", val_rows),
        ("train", train_rows, "test", test_rows),
        ("val", val_rows, "test", test_rows),
    ):
        a_v = {r["vendor_ice"] for r in a_rows}
        b_v = {r["vendor_ice"] for r in b_rows}
        a_t = {r["template_id"] for r in a_rows}
        b_t = {r["template_id"] for r in b_rows}
        assert not (a_v & b_v), f"Fuite vendor_ice entre {a_name} et {b_name}"
        assert not (a_t & b_t), f"Fuite template_id entre {a_name} et {b_name}"

    train_texts = [_read_txt(r["ocr_text_path"]) for r in train_rows]
    train_labels = [r["label"] for r in train_rows]
    train_groups = [r.get("cv_group_id") or r["vendor_ice"] for r in train_rows]
    train_ids = [r["doc_id"] for r in train_rows]

    val_texts = [_read_txt(r["ocr_text_path"]) for r in val_rows]
    val_labels = [r["label"] for r in val_rows]

    test_texts = [_read_txt(r["ocr_text_path"]) for r in test_rows]
    test_labels = [r["label"] for r in test_rows]

    clf = DocumentClassifier()
    report = clf.evaluate_and_fit(
        texts=train_texts,
        labels=train_labels,
        groups=train_groups,
        c_grid=c_grid,
        val_texts=val_texts,
        val_labels=val_labels,
        calibrate_threshold_with_autre=True,
        oof_export_path=oof_out_path,
        doc_ids=train_ids,
        model_version="clf-grouped-v3.0",
    )

    test_metrics = clf.evaluate_on_test(test_texts=test_texts, test_labels=test_labels)
    if model_out_path is not None:
        clf.save(model_out_path)
    return clf, report, test_metrics


class LLMZeroShotClassifier:
    """Baseline Zero-Shot LLM pour l'Expérience 2 du benchmark."""

    SYSTEM_PROMPT = (
        "Tu es un classifieur documentaire Procure-to-Pay. "
        "Classe le texte OCR dans exactement l'une des catégories : "
        "FACTURE, BON_COMMANDE, RIB, ATTESTATION, AUTRE. "
        'Réponds uniquement en JSON : {"doc_type": "...", "confidence": 0.0}.'
    )

    def __init__(self, llm_provider) -> None:
        self.llm_provider = llm_provider

    def predict(self, text: str) -> ClassificationResult:
        schema = {
            "type": "object",
            "properties": {
                "doc_type": {
                    "type": "string",
                    "enum": ["FACTURE", "BON_COMMANDE", "RIB", "ATTESTATION", "AUTRE"],
                },
                "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
            "required": ["doc_type", "confidence"],
        }
        res = self.llm_provider.generate_structured(
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=f"Texte OCR :\n{text[:4000]}",
            json_schema=schema,
        )
        doc_type = str(res.get("doc_type", "AUTRE")).upper()
        if doc_type not in (*DOC_CLASSES, "AUTRE"):
            doc_type = "AUTRE"
        conf = max(0.0, min(1.0, float(res.get("confidence", 0.5))))
        if conf < 0.60:
            doc_type = "AUTRE"
        return ClassificationResult(
            doc_type=doc_type,
            confidence=round(conf, 4),
            probabilities={doc_type: round(conf, 4)},
            classifier_name="llm-zero-shot",
        )


_DEFAULT_CLASSIFIER: Optional[DocumentClassifier] = None


def get_default_classifier(
    model_registry_dir: Optional[str | Path] = None,
) -> DocumentClassifier:
    global _DEFAULT_CLASSIFIER
    if _DEFAULT_CLASSIFIER is None:
        clf = DocumentClassifier()
        if model_registry_dir is not None:
            latest_pkl = Path(model_registry_dir) / "document_classifier_latest.pkl"
            if latest_pkl.exists():
                try:
                    clf.load(latest_pkl)
                    _DEFAULT_CLASSIFIER = clf
                    return _DEFAULT_CLASSIFIER
                except Exception:
                    pass
        clf.ensure_fitted()
        _DEFAULT_CLASSIFIER = clf
    return _DEFAULT_CLASSIFIER


def set_default_classifier(clf: Optional[DocumentClassifier]) -> None:
    """Remplace ou réinitialise à chaud le classifieur actif en mémoire."""
    global _DEFAULT_CLASSIFIER
    _DEFAULT_CLASSIFIER = clf


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Entraîne DocumentClassifier en StratifiedGroupKFold à partir d'un manifeste CSV."
    )
    parser.add_argument("--manifest", default="datasets/manifest.csv")
    parser.add_argument("--oof-out", default="datasets/oof_classifier_preds.csv")
    parser.add_argument("--model-out", default=None)
    args = parser.parse_args(argv)

    _, report, test_metrics = train_from_manifest(
        manifest_path=args.manifest,
        oof_out_path=args.oof_out,
        model_out_path=args.model_out,
    )
    print(
        json.dumps(
            {
                "cv_and_calibration": report.to_dict(),
                "disjoint_test_evaluation": test_metrics,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
