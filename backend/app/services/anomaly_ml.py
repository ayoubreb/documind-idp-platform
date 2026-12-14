"""R6 & ML Anti-Fraude : IsolationForest historique + Modèle Hybride Multi-Features GBDT/IsoForest avec SHAP exact."""

from decimal import Decimal
import math
from typing import Any, Optional
from uuid import UUID

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, IsolationForest
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.entities import (
    DocStatus,
    DocType,
    Document,
    Extraction,
    PurchaseOrder,
    Severity,
)
from app.services.compliance_engine import (
    ComplianceFinding,
    _norm_str,
    _to_date,
    _to_decimal,
    _val,
)


class StatisticalAnomalyDetector:
    """IsolationForest(n_estimators=100, contamination=0.05) sur historique (montant TTC, fréquence mensuelle)."""

    MIN_HISTORY_SAMPLES = 8

    def __init__(
        self,
        db: Optional[Session] = None,
        contamination: float = 0.05,
        random_state: int = 42,
    ) -> None:
        self.db = db
        self.contamination = contamination
        self.random_state = random_state

    def evaluate_from_history(
        self,
        candidate_amount: float,
        candidate_monthly_freq: float,
        historical_points: list[tuple[float, float]],
        vendor_name: str = "",
    ) -> Optional[ComplianceFinding]:
        """Évalue un couple (montant TTC, fréquence mensuelle) par rapport à un historique donné."""
        if len(historical_points) < self.MIN_HISTORY_SAMPLES or candidate_amount <= 0:
            return None

        x_train = np.array(historical_points, dtype=np.float64)
        mean = x_train.mean(axis=0)
        std = np.where(x_train.std(axis=0) < 1e-6, 1.0, x_train.std(axis=0))
        x_train_scaled = (x_train - mean) / std
        x_cand_scaled = (
            np.array([[candidate_amount, candidate_monthly_freq]], dtype=np.float64) - mean
        ) / std

        model = IsolationForest(
            n_estimators=100,
            contamination=self.contamination,
            random_state=self.random_state,
        )
        x_pool = np.vstack([x_train_scaled, x_cand_scaled])
        preds = model.fit_predict(x_pool)
        pred = int(preds[-1])
        # Doubler d'un garde-fou z-score (>= 2.8 sigmas) pour éviter les faux positifs sur séries constantes
        amount_z = abs(candidate_amount - float(mean[0])) / float(std[0])

        if pred == -1 and amount_z >= 2.8:
            median_hist = float(np.median(x_train[:, 0]))
            label = f" pour '{vendor_name}'" if vendor_name else ""
            return ComplianceFinding(
                rule_code="STAT_OUTLIER_AMOUNT",
                severity=Severity.MEDIUM,
                description=(
                    f"Montant TTC atypique ({candidate_amount:.2f}) détecté par IsolationForest{label} "
                    f"(médiane historique : {median_hist:.2f}, z-score : {amount_z:.1f})."
                ),
            )
        return None

    def evaluate(
        self,
        doc_type: DocType | str,
        extracted_data: dict[str, Any],
        current_document_id: Optional[UUID] = None,
    ) -> Optional[ComplianceFinding]:
        """Collecte l'historique fournisseur en base et applique IsolationForest (R6)."""
        dtype = doc_type.value if isinstance(doc_type, DocType) else str(doc_type)
        if dtype != "FACTURE" or self.db is None:
            return None

        ttc: Optional[Decimal] = _to_decimal(_val(extracted_data, "amount_ttc"))
        vendor = _norm_str(_val(extracted_data, "vendor_name"))
        if ttc is None or ttc <= Decimal("0"):
            return None

        stmt = (
            select(Document, Extraction)
            .join(Extraction, Extraction.document_id == Document.id)
            .where(Document.doc_type == DocType.FACTURE)
            .where(Document.status.in_([DocStatus.AUTO_VALIDATED, DocStatus.VALIDATED]))
        )
        if current_document_id is not None:
            stmt = stmt.where(Document.id != current_document_id)

        rows = self.db.execute(stmt).all()
        vendor_amounts: list[tuple[float, str]] = []
        global_amounts: list[tuple[float, str]] = []

        for doc, ext in rows:
            payload = ext.validated_data or ext.extracted_data or {}
            h_ttc = _to_decimal(_val(payload, "amount_ttc"))
            if h_ttc is None or h_ttc <= Decimal("0"):
                continue
            month_key = doc.created_at.strftime("%Y-%m")
            pt = (float(h_ttc), month_key)
            global_amounts.append(pt)
            if vendor and _norm_str(_val(payload, "vendor_name")) == vendor:
                vendor_amounts.append(pt)

        selected = (
            vendor_amounts
            if len(vendor_amounts) >= self.MIN_HISTORY_SAMPLES
            else global_amounts
        )
        if len(selected) < self.MIN_HISTORY_SAMPLES:
            return None

        month_counts: dict[str, int] = {}
        for _, mkey in selected:
            month_counts[mkey] = month_counts.get(mkey, 0) + 1

        history_points = [(amt, float(month_counts[mkey])) for amt, mkey in selected]
        avg_freq = float(sum(month_counts.values()) / max(1, len(month_counts)))
        return self.evaluate_from_history(
            candidate_amount=float(ttc),
            candidate_monthly_freq=avg_freq,
            historical_points=history_points,
            vendor_name=vendor,
        )


FRAUD_FEATURE_SPECS: list[tuple[str, str]] = [
    ("amount_ratio_vs_ref", "Ratio Montant TTC / Réf. Fournisseur"),
    ("po_overrun_pct", "Dépassement PO ou Cumul (%)"),
    ("invoice_velocity_7d", "Vélocité facturation (7 jours)"),
    ("iban_novelty_flag", "Divergence IBAN / Risque BEC"),
    ("payment_term_risk", "Anomalie délai d'échéance"),
    ("round_shell_score", "Facture ronde sans détail ni PO"),
    ("forensic_tamper_score", "Forensique Image & PDF (ELA)"),
    ("extraction_uncertainty", "Incertitude OCR/VLM & ID fiscal"),
]

_NUM_FEATURES = len(FRAUD_FEATURE_SPECS)
_COALITION_COUNT = 1 << _NUM_FEATURES  # 2^8 = 256 coalitions exactes
_COALITION_MASKS = np.array(
    [[bool((mask >> j) & 1) for j in range(_NUM_FEATURES)] for mask in range(_COALITION_COUNT)],
    dtype=bool,
)
_SHAP_WEIGHTS_BY_SIZE = np.array(
    [
        math.factorial(s) * math.factorial(_NUM_FEATURES - s - 1) / math.factorial(_NUM_FEATURES)
        for s in range(_NUM_FEATURES)
    ],
    dtype=np.float64,
)


def _generate_calibration_dataset(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Génère un corpus tabulaire P2P réaliste couvrant transactions légitimes et 4 typologies de fraude."""
    rng = np.random.default_rng(seed)
    legit_rows: list[list[float]] = []
    fraud_rows: list[list[float]] = []

    # 260 dossiers légitimes (contrats ronds ou décimaux, alignés PO, IBAN stable, PDF intègre)
    for _ in range(260):
        ratio = float(np.clip(rng.normal(1.0, 0.06), 0.75, 1.12))
        overrun = float(rng.choice([0.0, 0.0, 0.0, 0.5, 1.2]))
        velocity = float(rng.choice([0.0, 0.0, 1.0, 1.0, 2.0]))
        iban_nov = float(rng.choice([0.0, 0.0, 0.0, 0.0, 0.35], p=[0.88, 0.03, 0.03, 0.03, 0.03]))
        term_risk = float(rng.choice([0.0, 0.0, 0.0, 0.25], p=[0.80, 0.08, 0.07, 0.05]))
        round_shell = float(rng.choice([0.0, 0.0, 0.20]))
        forensic = float(np.clip(rng.beta(1.2, 18.0), 0.0, 0.28))
        uncert = float(np.clip(rng.beta(1.5, 14.0), 0.01, 0.30))
        legit_rows.append([ratio, overrun, velocity, iban_nov, term_risk, round_shell, forensic, uncert])

    # Typologie Fraude 1 (35 cas) : BEC / Fraude au faux RIB (changement soudain d'IBAN + parfois urgence paiement)
    for _ in range(35):
        legit_like_ratio = float(np.clip(rng.normal(1.05, 0.15), 0.85, 1.50))
        fraud_rows.append([
            legit_like_ratio,
            float(rng.uniform(0.0, 6.0)),
            float(rng.choice([0.0, 1.0, 2.0])),
            1.0,
            float(rng.choice([0.0, 0.80, 1.0])),
            float(rng.choice([0.0, 0.40])),
            float(rng.uniform(0.05, 0.55)),
            float(rng.uniform(0.05, 0.35)),
        ])

    # Typologie Fraude 2 (35 cas) : Falsification visuelle / PDF retouché (ELA élevé / polices altérées)
    for _ in range(35):
        fraud_rows.append([
            float(rng.uniform(1.0, 2.2)),
            float(rng.uniform(0.0, 25.0)),
            float(rng.choice([0.0, 1.0, 2.0])),
            float(rng.choice([0.0, 0.35, 1.0])),
            float(rng.choice([0.0, 0.25, 0.80])),
            float(rng.choice([0.0, 0.50])),
            float(rng.uniform(0.58, 0.98)),
            float(rng.uniform(0.08, 0.45)),
        ])

    # Typologie Fraude 3 (35 cas) : Surfacturation & Fractionnement de factures (Invoice Splitting / PO Overrun)
    for _ in range(35):
        fraud_rows.append([
            float(rng.uniform(1.18, 3.40)),
            float(rng.uniform(12.0, 85.0)),
            float(rng.uniform(2.0, 7.0)),
            float(rng.choice([0.0, 0.35])),
            float(rng.choice([0.0, 0.45, 0.80])),
            float(rng.choice([0.0, 0.40, 0.85])),
            float(rng.uniform(0.02, 0.30)),
            float(rng.uniform(0.05, 0.35)),
        ])

    # Typologie Fraude 4 (35 cas) : Facture coquille fictive (montant rond élevé sans PO ni lignes + échéance urgente + ID fiscal absent)
    for _ in range(35):
        fraud_rows.append([
            float(rng.uniform(1.40, 4.00)),
            float(rng.uniform(15.0, 50.0)),
            float(rng.uniform(1.0, 5.0)),
            float(rng.choice([0.35, 1.0])),
            float(rng.uniform(0.75, 1.0)),
            float(rng.uniform(0.75, 1.0)),
            float(rng.uniform(0.10, 0.65)),
            float(rng.uniform(0.35, 0.85)),
        ])

    x_all = np.array(legit_rows + fraud_rows, dtype=np.float64)
    y_all = np.array([0] * len(legit_rows) + [1] * len(fraud_rows), dtype=np.int64)
    return x_all, y_all


class _HybridFraudEngine:
    """Ensemble ML pré-calibré (StandardScaler + GradientBoosting + IsolationForest) avec validation stricte sans fuite."""

    def __init__(self) -> None:
        x_all, y_all = _generate_calibration_dataset(seed=42)
        # Split train/test strict AVANT tout ajustement du StandardScaler (ML Best Practices)
        x_train, x_test, y_train, y_test = train_test_split(
            x_all, y_all, test_size=0.20, stratify=y_all, random_state=42
        )

        self.scaler = StandardScaler()
        x_train_scaled = self.scaler.fit_transform(x_train)
        x_test_scaled = self.scaler.transform(x_test)

        self.gbdt = GradientBoostingClassifier(
            n_estimators=110,
            max_depth=3,
            learning_rate=0.06,
            subsample=0.85,
            random_state=42,
        )
        self.gbdt.fit(x_train_scaled, y_train)

        # IsolationForest entraîné uniquement sur la sous-population légitime du train set
        x_train_legit_scaled = x_train_scaled[y_train == 0]
        self.iso_forest = IsolationForest(
            n_estimators=100,
            contamination=0.06,
            random_state=42,
        )
        self.iso_forest.fit(x_train_legit_scaled)

        # Vecteur de référence légitime E[X | y=0] sur le train set pour la baseline SHAP
        self.background_reference = x_train[y_train == 0].mean(axis=0)

        # Métriques d'évaluation hors-échantillon sur X_test
        test_probs = self._predict_scaled_batch(x_test_scaled)
        test_preds = (test_probs >= 0.50).astype(np.int64)
        self.validation_metrics = {
            "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
            "f1_score": round(float(f1_score(y_test, test_preds)), 4),
            "train_samples": int(len(x_train)),
            "test_samples": int(len(x_test)),
        }

    def _predict_scaled_batch(self, x_scaled: np.ndarray) -> np.ndarray:
        gbdt_p = self.gbdt.predict_proba(x_scaled)[:, 1]
        # IsolationForest decision_function : positif = normal, négatif = outlier -> sigmoïde inversée dans [0, 1]
        iso_raw = self.iso_forest.decision_function(x_scaled)
        iso_p = 1.0 / (1.0 + np.exp(6.0 * (iso_raw + 0.04)))
        blended = np.clip(0.80 * gbdt_p + 0.20 * iso_p, 0.0, 1.0)
        return blended

    def predict_batch(self, x_raw: np.ndarray) -> np.ndarray:
        x_scaled = self.scaler.transform(x_raw)
        return self._predict_scaled_batch(x_scaled)

    def explain_exact_shap(self, x_instance: np.ndarray) -> tuple[float, float, np.ndarray]:
        """Calcule analytiquement les valeurs de Shapley exactes sur les 2^8 = 256 coalitions en une passe vectorisée."""
        x_bg = self.background_reference
        # Matrice (256, 8) où la ligne m remplace les features hors-coalition par la référence légitime x_bg
        coalition_matrix = np.where(_COALITION_MASKS, x_instance[None, :], x_bg[None, :])
        coalition_preds = self.predict_batch(coalition_matrix)

        base_value = float(coalition_preds[0])
        full_pred = float(coalition_preds[-1])
        shap_vals = np.zeros(_NUM_FEATURES, dtype=np.float64)

        all_indices = np.arange(_COALITION_COUNT, dtype=np.int64)
        popcounts = _COALITION_MASKS.sum(axis=1)

        for feat_idx in range(_NUM_FEATURES):
            bit = 1 << feat_idx
            without_mask = (all_indices & bit) == 0
            idx_without = all_indices[without_mask]
            idx_with = idx_without | bit
            sizes = popcounts[idx_without]
            weights = _SHAP_WEIGHTS_BY_SIZE[sizes]
            marginal = coalition_preds[idx_with] - coalition_preds[idx_without]
            shap_vals[feat_idx] = float(np.sum(weights * marginal))

        return base_value, full_pred, shap_vals


_DEFAULT_FRAUD_ENGINE: Optional[_HybridFraudEngine] = None


def get_fraud_engine() -> _HybridFraudEngine:
    global _DEFAULT_FRAUD_ENGINE
    if _DEFAULT_FRAUD_ENGINE is None:
        _DEFAULT_FRAUD_ENGINE = _HybridFraudEngine()
    return _DEFAULT_FRAUD_ENGINE


class FraudMLDetector:
    """Orchestrateur de scoring de fraude multi-features + explicabilité SHAP exacte pour les pièces P2P."""

    ALERT_MEDIUM_THRESHOLD = 0.58
    ALERT_CRITICAL_THRESHOLD = 0.78

    def __init__(self, db: Optional[Session] = None) -> None:
        self.db = db
        self.engine = get_fraud_engine()

    def build_feature_vector(
        self,
        doc_type: DocType | str,
        extracted_data: dict[str, Any],
        s_ocr: float = 0.95,
        s_llm: float = 0.92,
        forensic_tamper_score: float = 0.0,
        iban_novelty_flag: float = 0.0,
        po_cumulative_overrun_pct: float = 0.0,
        invoice_count_last_7d: int = 0,
        vendor_median_ttc: Optional[float] = None,
    ) -> np.ndarray:
        """Construit le vecteur des 8 variables métier avec imputation explicite des valeurs manquantes (NULL)."""
        dtype = doc_type.value if isinstance(doc_type, DocType) else str(doc_type)
        ttc = _to_decimal(_val(extracted_data, "amount_ttc"))
        ttc_f = float(ttc) if (ttc is not None and ttc > Decimal("0")) else 0.0

        # 1 & 2. Ratio montant vs référence PO/historique & dépassement PO (%)
        po_ref = _norm_str(_val(extracted_data, "po_reference") or _val(extracted_data, "po_number"))
        ref_amount: Optional[float] = vendor_median_ttc
        single_overrun_pct = 0.0

        if po_ref and self.db is not None:
            po = self.db.scalar(select(PurchaseOrder).where(PurchaseOrder.po_number == po_ref))
            if po is not None and Decimal(str(po.expected_amount_ttc)) > Decimal("0"):
                exp_f = float(po.expected_amount_ttc)
                ref_amount = exp_f
                if ttc_f > exp_f:
                    single_overrun_pct = ((ttc_f - exp_f) / exp_f) * 100.0
        elif dtype == "FACTURE" and not po_ref:
            # Absence de référence PO sur une facture : signal de contournement d'engagement modéré
            single_overrun_pct = 12.0

        amount_ratio = (ttc_f / ref_amount) if (ref_amount and ref_amount > 0 and ttc_f > 0) else 1.0
        amount_ratio = float(np.clip(amount_ratio, 0.2, 6.0))
        po_overrun = float(np.clip(max(single_overrun_pct, po_cumulative_overrun_pct), 0.0, 120.0))

        # 3. Vélocité facturation 7 jours
        velocity = float(min(10, max(0, invoice_count_last_7d)))

        # 4. Nouveauté / divergence IBAN
        iban_flag = float(np.clip(iban_novelty_flag, 0.0, 1.0))

        # 5. Risque délai d'échéance (avec encodage explicite des dates absentes)
        iss_d = _to_date(_val(extracted_data, "issue_date"))
        due_d = _to_date(_val(extracted_data, "due_date"))
        if dtype == "FACTURE":
            if iss_d is not None and due_d is not None:
                delta_days = (due_d - iss_d).days
                if delta_days < 0:
                    term_risk = 1.0
                elif delta_days < 5:
                    term_risk = 0.82
                elif delta_days > 120:
                    term_risk = 0.45
                else:
                    term_risk = 0.0
            else:
                term_risk = 0.22
        else:
            term_risk = 0.0

        # 6. Facture coquille : montant rond multiple de 1000 >= 10000 SANS PO ET SANS lignes détaillées
        line_items = extracted_data.get("line_items")
        has_lines = isinstance(line_items, list) and len(line_items) > 0
        is_round_thousand = ttc_f >= 10000.0 and abs(ttc_f % 1000.0) < 0.01
        if dtype == "FACTURE" and is_round_thousand and not po_ref and not has_lines:
            round_shell = 0.90
        elif dtype == "FACTURE" and is_round_thousand and not po_ref:
            round_shell = 0.45
        else:
            round_shell = 0.0

        # 7. Score forensique image/PDF
        forensic = float(np.clip(forensic_tamper_score, 0.0, 1.0))

        # 8. Incertitude OCR/VLM + absence d'identifiant fiscal légal
        base_uncert = 1.0 - min(max(0.0, s_ocr), max(0.0, s_llm))
        tax_missing_penalty = (
            0.28
            if (dtype in {"FACTURE", "ATTESTATION"} and not _val(extracted_data, "vendor_tax_id"))
            else 0.0
        )
        uncertainty = float(np.clip(base_uncert + tax_missing_penalty, 0.0, 1.0))

        return np.array(
            [
                round(amount_ratio, 4),
                round(po_overrun, 4),
                round(velocity, 4),
                round(iban_flag, 4),
                round(term_risk, 4),
                round(round_shell, 4),
                round(forensic, 4),
                round(uncertainty, 4),
            ],
            dtype=np.float64,
        )

    def evaluate_and_explain(
        self,
        doc_type: DocType | str,
        extracted_data: dict[str, Any],
        s_ocr: float = 0.95,
        s_llm: float = 0.92,
        forensic_report: Optional[dict[str, Any]] = None,
        iban_novelty_flag: float = 0.0,
        po_cumulative_overrun_pct: float = 0.0,
        invoice_count_last_7d: int = 0,
        vendor_median_ttc: Optional[float] = None,
        supplier_key: Optional[str] = None,
    ) -> tuple[dict[str, Any], Optional[ComplianceFinding]]:
        """Calcule le score de risque fraude ML, les contributions SHAP exactes et l'alerte éventuelle."""
        forensic_dict = forensic_report or {}
        tamper_score = float(forensic_dict.get("tamper_score", 0.0) or 0.0)

        x_vec = self.build_feature_vector(
            doc_type=doc_type,
            extracted_data=extracted_data,
            s_ocr=s_ocr,
            s_llm=s_llm,
            forensic_tamper_score=tamper_score,
            iban_novelty_flag=iban_novelty_flag,
            po_cumulative_overrun_pct=po_cumulative_overrun_pct,
            invoice_count_last_7d=invoice_count_last_7d,
            vendor_median_ttc=vendor_median_ttc,
        )
        base_val, risk_score, shap_vals = self.engine.explain_exact_shap(x_vec)

        if risk_score >= self.ALERT_CRITICAL_THRESHOLD:
            risk_level = "CRITICAL"
        elif risk_score >= self.ALERT_MEDIUM_THRESHOLD:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        contributions: list[dict[str, Any]] = []
        for idx, (feat_key, feat_label) in enumerate(FRAUD_FEATURE_SPECS):
            phi = float(shap_vals[idx])
            contributions.append(
                {
                    "feature": feat_key,
                    "label": feat_label,
                    "feature_value": round(float(x_vec[idx]), 4),
                    "shap_value": round(phi, 5),
                    "abs_impact": round(abs(phi), 5),
                    "direction": "RISK_UP" if phi >= 0 else "RISK_DOWN",
                }
            )
        contributions.sort(key=lambda c: c["abs_impact"], reverse=True)

        analysis_payload: dict[str, Any] = {
            "fraud_risk_score": round(risk_score, 4),
            "risk_level": risk_level,
            "base_value": round(base_val, 5),
            "shap_sum_check": round(base_val + float(np.sum(shap_vals)), 5),
            "model_name": "hybrid-gbdt-isoforest-shap-v2",
            "validation_metrics": self.engine.validation_metrics,
            "shap_contributions": contributions,
            "forensics": forensic_dict,
            "supplier_key": supplier_key,
        }

        finding: Optional[ComplianceFinding] = None
        if risk_score >= self.ALERT_MEDIUM_THRESHOLD:
            top_drivers = [
                f"{c['label']} (+{c['shap_value']:.2f})"
                for c in contributions
                if c["shap_value"] > 0.02
            ][:2]
            drivers_txt = ", ".join(top_drivers) if top_drivers else "profil multivarié atypique"
            sev = (
                Severity.CRITICAL
                if risk_score >= self.ALERT_CRITICAL_THRESHOLD
                else Severity.MEDIUM
            )
            finding = ComplianceFinding(
                rule_code="ML_FRAUD_RISK_HIGH",
                severity=sev,
                description=(
                    f"Score de risque fraude ML élevé ({risk_score * 100:.1f}%) — "
                    f"facteurs SHAP dominants : {drivers_txt}."
                ),
            )

        return analysis_payload, finding
