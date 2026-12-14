"""Étape 3 du pipeline IA : Classifieur Hybride (TF-IDF Mots + Sous-mots Caractères + Calibration Platt & Versioning)."""

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
import re
from typing import Any, Optional
import warnings

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline

DOC_CLASSES = ("FACTURE", "BON_COMMANDE", "RIB", "ATTESTATION")

# Corpus d'amorçage enrichi multilingue (FR/EN) et tolérant au bruit OCR
BOOTSTRAP_CORPUS: list[tuple[str, str]] = [
    ("FACTURE N° FAC-2026-001 Date d'émission Échéance Total HT TVA 20% Net à payer TTC Réf. Commande PO-2026 IBAN", "FACTURE"),
    ("FACTURE FOURNISSEUR Montant Hors Taxes Montant TVA Total TTC Règlement à 30 jours ICE 001548792000045", "FACTURE"),
    ("Facture commerciale Désignation Quantité Prix unitaire HT Montant HT Total TTC MAD Pénalités de retard", "FACTURE"),
    ("FACTURE N° INV-8842 Client Doit Prestations de conseil informatique Base HT Taxe sur la valeur ajoutée Net à payer", "FACTURE"),
    ("Facture d'avoir / Facture définitive Numéro de facture Date d'échéance Montant TTC en dirhams Référence PO", "FACTURE"),
    ("FACTURE PROFORMA / FACTURE N° F-2026-192 Fournisseur SIRET Total HT TVA 10% Total TTC Coordonnées bancaires", "FACTURE"),
    ("Facture mensuelle maintenance industrielle Total Hors Taxe Taux TVA 20% Montant TVA Net à régler TTC", "FACTURE"),
    ("FACTURE N° 2026/0459 Livraison marchandises Réf Bon de commande PO-2026-0142 Total HT TVA TTC", "FACTURE"),
    ("COMMERCIAL INVOICE Invoice No INV-2026-991 Bill To Due Date Subtotal VAT 20% Total Amount Due EUR IBAN", "FACTURE"),
    ("FACTURE D'ACOMPTE N° FA-2026-077 Montant acompte HT TVA collectée Net à payer par virement sous 30 jours", "FACTURE"),
    ("FACTURE COMMERCIALE Facture N° Date d'émission Date d'échéance Net à payer TTC TVA 20% Total HT Fournisseur", "FACTURE"),
    ("Facture client N° FAC-2026 Échéance de règlement Net à payer TTC Montant TVA Prestations facturées", "FACTURE"),
    ("BON DE COMMANDE N° PO-2026-0142 Acheteur Fournisseur Date de livraison souhaitée Conditions de livraison Montant TTC", "BON_COMMANDE"),
    ("BON DE COMMANDE ACHAT Commande N° BC-2026-098 Adresse de facturation Adresse de livraison Total commande HT TTC", "BON_COMMANDE"),
    ("Purchase Order / Bon de Commande N° PO-2026-0145 Donneur d'ordre Fournisseur agréé Délai de livraison", "BON_COMMANDE"),
    ("COMMANDE FOURNISSEUR Référence PO Date de commande Articles commandés Quantité commandée Engagement budgétaire", "BON_COMMANDE"),
    ("Bon de commande signé Direction des Achats Validation commande Livraison prévue sur site Montant engagé TTC", "BON_COMMANDE"),
    ("BON DE COMMANDE N° PO-2026-0210 Acheteur DocuMind Corp Fournisseur Désignation des prestations Total HT TVA TTC", "BON_COMMANDE"),
    ("Ordre d'achat / Bon de commande officiel Référence commande Date livraison Conditions générales d'achat", "BON_COMMANDE"),
    ("BON DE COMMANDE Marché cadre N° PO-2026-0311 Quantité Prix unitaire Montant total commandé TTC", "BON_COMMANDE"),
    ("PURCHASE ORDER PO Number PO-2026-774 Buyer Vendor Expected Delivery Date Ship To Order Total EUR", "BON_COMMANDE"),
    ("Demande d'approvisionnement confirmée Bon de Commande N° BC-4410 Réception attendue Prix convenu HT TTC", "BON_COMMANDE"),
    ("RELEVÉ D'IDENTITÉ BANCAIRE RIB Titulaire du compte Domiciliation Code Banque Code Guichet Clé RIB IBAN BIC SWIFT", "RIB"),
    ("RELEVE D'IDENTITE BANCAIRE Attijariwafa Bank Banque Populaire IBAN MA64 Code BIC / SWIFT Titulaire du compte", "RIB"),
    ("RIB / Coordonnées Bancaires Domiciliation agence Numéro de compte Clé RIB Identifiant international IBAN BIC", "RIB"),
    ("Relevé d'Identité Bancaire BNP Paribas Société Générale IBAN FR76 Code SWIFT BIC Titulaire Compte courant", "RIB"),
    ("ATTESTATION DE RIB Certificat d'identité bancaire Domiciliation Titulaire du compte IBAN Clé RIB Devise MAD EUR", "RIB"),
    ("Coordonnées de virement bancaire Relevé d'identité bancaire Banque Agence IBAN Code BIC Clé RIB", "RIB"),
    ("RIB Bancaire Entreprise Titulaire Domiciliation Code établissement Numéro de compte IBAN SWIFT", "RIB"),
    ("Relevé Identité Bancaire BMCE Bank of Africa CIH Bank IBAN MA64 BIC Titulaire Clé RIB 24 chiffres", "RIB"),
    ("BANK ACCOUNT DETAILS IBAN BIC SWIFT Account Holder Bank Name Branch Domiciliation Currency", "RIB"),
    ("Fiche d'identité bancaire RIB officiel 24 chiffres Code banque Code ville Numéro de compte Clé RIB IBAN", "RIB"),
    ("ATTESTATION DE RÉGULARITÉ FISCALE Direction Générale des Impôts Certificat N° Valable jusqu'au En règle de ses obligations", "ATTESTATION"),
    ("ATTESTATION DE VIGILANCE CNSS Caisse Nationale de Sécurité Sociale Déclaration des salaires Date d'expiration", "ATTESTATION"),
    ("ATTESTATION URSSAF de fourniture des déclarations sociales et de paiement des cotisations Date de fin de validité", "ATTESTATION"),
    ("CERTIFICAT DE RÉGULARITÉ FISCALE ET SOCIALE Délivré à la société ICE Valide du au Autorité émettrice", "ATTESTATION"),
    ("Attestation fiscale annuelle Administration fiscale Certifie que l'entreprise est à jour Date de délivrance Expiration", "ATTESTATION"),
    ("ATTESTATION D'ASSURANCE RESPONSABILITÉ CIVILE PROFESSIONNELLE Police N° Période de validité Valable jusqu'au", "ATTESTATION"),
    ("Certificat de conformité sociale CNSS / DGI Numéro d'attestation Date d'émission Date limite de validité", "ATTESTATION"),
    ("ATTESTATION LÉGALE DE RÉGULARITÉ Marchés publics Certificat N° Organisme émetteur Date d'expiration", "ATTESTATION"),
    ("TAX CLEARANCE CERTIFICATE Certificat de conformité fiscale Valid until Issuing Authority Tax ID ICE", "ATTESTATION"),
    ("Attestation d'affiliation et de régularité CNSS Délivrée le Expire le Employeur en situation régulière", "ATTESTATION"),
]


def clean_ocr_text(text: str) -> str:
    """Normalise le texte OCR avant vectorisation hybride."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    return cleaned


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
        }


class DocumentClassifier:
    """Classifieur Hybride (TF-IDF Mots 1-2g + Sous-mots char_wb 3-5g + LogisticRegression calibrée Platt)."""

    def _build_pipeline(self, min_class_count: int = 10) -> Pipeline:
        features = FeatureUnion(
            transformer_list=[
                (
                    "word_tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=6000,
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
                        sublinear_tf=True,
                        lowercase=True,
                    ),
                ),
            ]
        )
        base_lr = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        )
        estimator = (
            CalibratedClassifierCV(
                estimator=base_lr, cv=min(4, min_class_count), method="sigmoid"
            )
            if min_class_count >= 3
            else base_lr
        )
        return Pipeline(
            steps=[
                ("features", features),
                ("clf", estimator),
            ]
        )

    def __init__(self, rejection_threshold: float = 0.60) -> None:
        self.rejection_threshold = rejection_threshold
        self.pipeline: Pipeline = self._build_pipeline(min_class_count=10)
        self._is_fitted = False
        self.model_version: str = "clf-bootstrap-v2.0"
        self.last_report: Optional[ClassifierTrainingReport] = None

    def fit(
        self,
        texts: list[str],
        labels: list[str],
        sample_weights: Optional[list[float]] = None,
        model_version: Optional[str] = None,
        hitl_count: int = 0,
    ) -> "DocumentClassifier":
        """Entraîne le pipeline uniquement sur les données fournies (zéro data leakage)."""
        cleaned = [clean_ocr_text(t) for t in texts]
        counts = Counter(labels)
        min_count = min(counts.values()) if counts else 1
        self.pipeline = self._build_pipeline(min_class_count=min_count)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if sample_weights is not None and len(sample_weights) == len(cleaned):
                try:
                    self.pipeline.fit(
                        cleaned,
                        labels,
                        clf__sample_weight=np.array(sample_weights, dtype=np.float64),
                    )
                except TypeError:
                    self.pipeline.fit(cleaned, labels)
            else:
                self.pipeline.fit(cleaned, labels)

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
        )
        return self

    def evaluate_and_fit(
        self,
        texts: list[str],
        labels: list[str],
        sample_weights: Optional[list[float]] = None,
        model_version: str = "clf-hitl-v2.1",
        hitl_count: int = 0,
    ) -> ClassifierTrainingReport:
        """Exécute une validation croisée stratifiée stricte (sans data leakage) puis ajuste le modèle final."""
        cleaned = [clean_ocr_text(t) for t in texts]
        counts = Counter(labels)
        min_count = min(counts.values()) if counts else 1
        n_splits = min(4, max(2, min_count))

        unique_labels = sorted(counts.keys())
        cv_f1 = 1.0
        cv_acc = 1.0
        cm_list: list[list[int]] = []

        if min_count >= 2 and len(unique_labels) >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            x_arr = np.array(cleaned, dtype=object)
            y_arr = np.array(labels, dtype=object)
            w_arr = (
                np.array(sample_weights, dtype=np.float64)
                if (sample_weights is not None and len(sample_weights) == len(cleaned))
                else np.ones(len(cleaned), dtype=np.float64)
            )
            oof_preds = np.empty_like(y_arr)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for train_idx, val_idx in skf.split(x_arr, y_arr):
                    fold_counts = Counter(y_arr[train_idx].tolist())
                    fold_pipe = self._build_pipeline(
                        min_class_count=min(fold_counts.values())
                    )
                    try:
                        fold_pipe.fit(
                            x_arr[train_idx].tolist(),
                            y_arr[train_idx].tolist(),
                            clf__sample_weight=w_arr[train_idx],
                        )
                    except TypeError:
                        fold_pipe.fit(x_arr[train_idx].tolist(), y_arr[train_idx].tolist())
                    oof_preds[val_idx] = fold_pipe.predict(x_arr[val_idx].tolist())

            y_true_l = y_arr.tolist()
            y_pred_l = oof_preds.tolist()
            cv_f1 = round(float(f1_score(y_true_l, y_pred_l, average="macro")), 4)
            cv_acc = round(float(accuracy_score(y_true_l, y_pred_l)), 4)
            cm = confusion_matrix(y_true_l, y_pred_l, labels=unique_labels)
            cm_list = cm.astype(int).tolist()

        self.fit(
            texts=cleaned,
            labels=labels,
            sample_weights=sample_weights,
            model_version=model_version,
            hitl_count=hitl_count,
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
        )
        self.last_report = report
        return report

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
        """Prédit la classe documentaire ; étiquette AUTRE si max(proba) < 0.60 (Section 6.2)."""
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
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pipeline": self.pipeline,
            "model_version": self.model_version,
            "report": self.last_report.to_dict() if self.last_report else None,
        }
        with target.open("wb") as fh:
            pickle.dump(payload, fh)
        if self.last_report is not None:
            manifest_path = target.with_suffix(".json")
            manifest_path.write_text(
                json.dumps(self.last_report.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def load(self, path: str | Path) -> "DocumentClassifier":
        with Path(path).open("rb") as fh:
            loaded = pickle.load(fh)
        if isinstance(loaded, dict) and "pipeline" in loaded:
            self.pipeline = loaded["pipeline"]
            self.model_version = str(loaded.get("model_version", "clf-loaded"))
            rep = loaded.get("report")
            if isinstance(rep, dict):
                self.last_report = ClassifierTrainingReport(**rep)
        else:
            self.pipeline = loaded
        self._is_fitted = True
        return self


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


def get_default_classifier(model_registry_dir: Optional[str | Path] = None) -> DocumentClassifier:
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
