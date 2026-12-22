"""Dossier Fournisseur 360° : Entity Resolution multi-documents & contrôles croisés P2P (RIB, Attestation, PO)."""

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from typing import Any, Optional
from uuid import UUID

from rapidfuzz import fuzz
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


def canonicalize_vendor_name(raw: Optional[str]) -> str:
    """Normalise une raison sociale pour la résolution d'entités (S.A.R.L. -> SARL, ponctuation)."""
    if not raw:
        return ""
    s = str(raw).upper()
    s = re.sub(r"\bS\.?\s*A\.?\s*R\.?\s*L\.?\b", "SARL", s)
    s = re.sub(r"\bS\.?\s*A\.?\s*S\.?\b", "SAS", s)
    s = re.sub(r"\bS\.?\s*A\.?\b", "SA", s)
    s = re.sub(r"[^A-Z0-9À-Ÿ ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def clean_iban_str(raw: Optional[str]) -> str:
    if not raw:
        return ""
    return re.sub(r"[\s\-]", "", str(raw)).upper()


def clean_tax_id_str(raw: Optional[str]) -> str:
    if not raw:
        return ""
    return re.sub(r"\s+", "", str(raw))


@dataclass
class CrossDocSignals:
    """Signaux extraits du Dossier 360° pour alimenter le moteur de règles et le modèle ML Anti-Fraude."""

    findings: list[ComplianceFinding] = field(default_factory=list)
    iban_novelty_flag: float = 0.0
    po_cumulative_overrun_pct: float = 0.0
    invoice_count_last_7d: int = 0
    vendor_median_ttc: Optional[float] = None
    has_validated_rib: bool = False
    has_valid_attestation: bool = False
    supplier_key: Optional[str] = None


class _SupplierBucket:
    """Agrégateur interne d'une entité fournisseur résolue."""

    def __init__(self, canonical_name: str, tax_id: Optional[str] = None) -> None:
        self.canonical_name = canonical_name
        self.tax_id = tax_id or None
        self.aliases: set[str] = {canonical_name} if canonical_name else set()
        self.purchase_orders: list[PurchaseOrder] = []
        self.docs: list[tuple[Document, Optional[Extraction]]] = []

    @property
    def supplier_key(self) -> str:
        if self.tax_id:
            return self.tax_id
        slug = re.sub(r"[^A-Z0-9]+", "-", self.canonical_name).strip("-")
        return slug or "UNKNOWN-SUPPLIER"

    def matches(self, cand_name: str, cand_tax_id: str) -> bool:
        if self.tax_id and cand_tax_id and self.tax_id == cand_tax_id:
            return True
        if cand_name and self.canonical_name:
            if fuzz.WRatio(cand_name, self.canonical_name) >= 88.0:
                return True
            for al in self.aliases:
                if fuzz.WRatio(cand_name, al) >= 90.0:
                    return True
        return False

    def absorb_identity(self, raw_name: Optional[str], cand_tax_id: str) -> None:
        if cand_tax_id and not self.tax_id:
            self.tax_id = cand_tax_id
        if raw_name and str(raw_name).strip():
            self.aliases.add(str(raw_name).strip())
            if not self.canonical_name:
                self.canonical_name = canonicalize_vendor_name(raw_name)


class Supplier360Service:
    """Construit la vue Dossier Fournisseur 360° et évalue les règles inter-documents (R7, R8, R4b)."""

    def __init__(
        self, db: Optional[Session], reference_date: Optional[date] = None
    ) -> None:
        self.db = db
        self.reference_date = reference_date or date.today()

    def _build_buckets(
        self, exclude_doc_id: Optional[UUID] = None
    ) -> list[_SupplierBucket]:
        if self.db is None:
            return []

        buckets: list[_SupplierBucket] = []

        def _find_or_create(
            raw_name: Optional[str], raw_tax: Optional[str]
        ) -> Optional[_SupplierBucket]:
            c_name = canonicalize_vendor_name(raw_name)
            c_tax = clean_tax_id_str(raw_tax)
            if not c_name and not c_tax:
                return None
            for b in buckets:
                if b.matches(c_name, c_tax):
                    b.absorb_identity(raw_name, c_tax)
                    return b
            nb = _SupplierBucket(canonical_name=c_name or c_tax, tax_id=c_tax or None)
            nb.absorb_identity(raw_name, c_tax)
            buckets.append(nb)
            return nb

        for po in self.db.scalars(select(PurchaseOrder)).all():
            b = _find_or_create(po.vendor_name, po.vendor_tax_id)
            if b is not None:
                b.purchase_orders.append(po)

        docs = self.db.scalars(
            select(Document).order_by(Document.created_at.desc())
        ).all()
        for doc in docs:
            if exclude_doc_id is not None and doc.id == exclude_doc_id:
                continue
            ext = doc.extractions[0] if doc.extractions else None
            payload = (ext.validated_data or ext.extracted_data or {}) if ext else {}
            v_name = _val(payload, "vendor_name") or _val(payload, "account_holder")
            v_tax = _val(payload, "vendor_tax_id")
            b = _find_or_create(v_name, v_tax)
            if b is not None:
                b.docs.append((doc, ext))

        return buckets

    def evaluate_invoice_360(
        self,
        doc_type: DocType | str,
        extracted_data: dict[str, Any],
        current_document_id: Optional[UUID] = None,
    ) -> CrossDocSignals:
        """Évalue la cohérence 360° d'une facture vis-à-vis du RIB, de l'Attestation et du cumul PO du fournisseur."""
        dtype = doc_type.value if isinstance(doc_type, DocType) else str(doc_type)
        signals = CrossDocSignals()
        if dtype != "FACTURE" or self.db is None:
            return signals

        raw_vendor = _val(extracted_data, "vendor_name")
        raw_tax = _val(extracted_data, "vendor_tax_id")
        c_name = canonicalize_vendor_name(raw_vendor)
        c_tax = clean_tax_id_str(raw_tax)
        inv_iban = clean_iban_str(_val(extracted_data, "iban"))
        inv_ttc = _to_decimal(_val(extracted_data, "amount_ttc"))
        po_ref = _norm_str(_val(extracted_data, "po_reference"))

        if not inv_iban:
            signals.iban_novelty_flag = 0.35

        buckets = self._build_buckets(exclude_doc_id=current_document_id)
        matched_bucket: Optional[_SupplierBucket] = None
        for b in buckets:
            if b.matches(c_name, c_tax):
                matched_bucket = b
                break

        if matched_bucket is None:
            return signals

        signals.supplier_key = matched_bucket.supplier_key

        validated_statuses = {DocStatus.AUTO_VALIDATED, DocStatus.VALIDATED}
        rib_ibans: set[str] = set()
        hist_invoice_ibans: set[str] = set()
        hist_ttc_values: list[float] = []
        attestation_expiries: list[date] = []
        recent_cutoff = self.reference_date - timedelta(days=7)
        recent_count = 0

        for doc, ext in matched_bucket.docs:
            if doc.status == DocStatus.REJECTED or ext is None:
                continue
            payload = ext.validated_data or ext.extracted_data or {}

            if doc.doc_type == DocType.RIB and doc.status in validated_statuses:
                r_iban = clean_iban_str(_val(payload, "iban"))
                if r_iban:
                    rib_ibans.add(r_iban)

            elif doc.doc_type == DocType.FACTURE:
                doc_d = _to_date(_val(payload, "issue_date")) or doc.created_at.date()
                if doc_d >= recent_cutoff:
                    recent_count += 1
                if doc.status in validated_statuses:
                    h_iban = clean_iban_str(_val(payload, "iban"))
                    if h_iban:
                        hist_invoice_ibans.add(h_iban)
                    h_ttc = _to_decimal(_val(payload, "amount_ttc"))
                    if h_ttc is not None and h_ttc > Decimal("0"):
                        hist_ttc_values.append(float(h_ttc))

            elif doc.doc_type == DocType.ATTESTATION:
                exp_d = _to_date(_val(payload, "expiry_date"))
                if exp_d is not None:
                    attestation_expiries.append(exp_d)

        signals.invoice_count_last_7d = recent_count
        signals.has_validated_rib = len(rib_ibans) > 0
        if hist_ttc_values:
            sorted_vals = sorted(hist_ttc_values)
            mid = len(sorted_vals) // 2
            signals.vendor_median_ttc = (
                sorted_vals[mid]
                if len(sorted_vals) % 2 == 1
                else (sorted_vals[mid - 1] + sorted_vals[mid]) / 2.0
            )

        # R7 — IBAN_RIB_MISMATCH (CRITICAL) : détection de fraude au faux RIB / changement d'IBAN non autorisé
        reference_ibans = rib_ibans if rib_ibans else hist_invoice_ibans
        if inv_iban and reference_ibans and inv_iban not in reference_ibans:
            signals.iban_novelty_flag = 1.0
            src_label = (
                "RIB validé" if rib_ibans else "historique des factures validées"
            )
            expected_sample = sorted(reference_ibans)[0]
            signals.findings.append(
                ComplianceFinding(
                    rule_code="IBAN_RIB_MISMATCH",
                    severity=Severity.CRITICAL,
                    description=(
                        f"Alerte Fraude au RIB (BEC) : l'IBAN facturé '{inv_iban}' diverge du {src_label} "
                        f"du fournisseur '{matched_bucket.canonical_name}' (attendu : '{expected_sample}')."
                    ),
                )
            )

        # R8 — SUPPLIER_ATTESTATION_EXPIRED (CRITICAL) : attestation fournisseur expirée dans le dossier 360°
        if attestation_expiries:
            best_expiry = max(attestation_expiries)
            if best_expiry >= self.reference_date:
                signals.has_valid_attestation = True
            else:
                signals.findings.append(
                    ComplianceFinding(
                        rule_code="SUPPLIER_ATTESTATION_EXPIRED",
                        severity=Severity.CRITICAL,
                        description=(
                            f"Dossier 360° non conforme : l'attestation de régularité du fournisseur "
                            f"'{matched_bucket.canonical_name}' est expirée depuis le {best_expiry.isoformat()}."
                        ),
                    )
                )

        # R4b — PO_CUMULATIVE_OVERRUN (CRITICAL) : détection du fractionnement de factures (Invoice Splitting) sur un PO
        if po_ref and inv_ttc is not None and inv_ttc > Decimal("0"):
            matched_po = next(
                (
                    p
                    for p in matched_bucket.purchase_orders
                    if _norm_str(p.po_number) == po_ref
                ),
                None,
            )
            if matched_po is not None and Decimal(
                str(matched_po.expected_amount_ttc)
            ) > Decimal("0"):
                expected_po_ttc = Decimal(str(matched_po.expected_amount_ttc))
                prior_po_sum = Decimal("0.00")
                prior_po_count = 0
                for doc, ext in matched_bucket.docs:
                    if (
                        doc.doc_type == DocType.FACTURE
                        and doc.status in validated_statuses
                        and ext is not None
                    ):
                        pl = ext.validated_data or ext.extracted_data or {}
                        if _norm_str(_val(pl, "po_reference")) == po_ref:
                            p_ttc = _to_decimal(_val(pl, "amount_ttc"))
                            if p_ttc is not None and p_ttc > Decimal("0"):
                                prior_po_sum += p_ttc
                                prior_po_count += 1

                cumulative_ttc = prior_po_sum + inv_ttc
                if cumulative_ttc > expected_po_ttc:
                    signals.po_cumulative_overrun_pct = float(
                        ((cumulative_ttc - expected_po_ttc) / expected_po_ttc)
                        * Decimal("100")
                    )

                if prior_po_count >= 1 and cumulative_ttc > (
                    expected_po_ttc * Decimal("1.02")
                ):
                    over_pct = (
                        (cumulative_ttc - expected_po_ttc)
                        * Decimal("100")
                        / expected_po_ttc
                    ).quantize(Decimal("0.01"))
                    signals.findings.append(
                        ComplianceFinding(
                            rule_code="PO_CUMULATIVE_OVERRUN",
                            severity=Severity.CRITICAL,
                            description=(
                                f"Fractionnement / dépassement cumulé sur PO '{po_ref}' (+{over_pct}%) : "
                                f"{prior_po_count} facture(s) déjà validée(s) ({prior_po_sum:.2f}) + facture courante "
                                f"({inv_ttc:.2f}) = {cumulative_ttc:.2f} > plafond PO ({expected_po_ttc:.2f})."
                            ),
                        )
                    )

        return signals

    def _serialize_bucket(
        self, b: _SupplierBucket, include_details: bool = False
    ) -> dict[str, Any]:
        validated_statuses = {DocStatus.AUTO_VALIDATED, DocStatus.VALIDATED}
        rib_ibans: list[str] = []
        attestation_dates: list[date] = []
        invoiced_ttc = Decimal("0.00")
        doc_counts: dict[str, int] = {
            "FACTURE": 0,
            "BON_COMMANDE": 0,
            "RIB": 0,
            "ATTESTATION": 0,
        }
        open_anomalies = 0
        fraud_scores: list[float] = []
        doc_items: list[dict[str, Any]] = []

        for doc, ext in b.docs:
            dtype_str = doc.doc_type.value if doc.doc_type else "AUTRE"
            if dtype_str in doc_counts:
                doc_counts[dtype_str] += 1
            unresolved = [a for a in doc.anomalies if not a.resolved]
            open_anomalies += len(unresolved)

            payload = (ext.validated_data or ext.extracted_data or {}) if ext else {}
            f_analysis = (ext.fraud_analysis or {}) if ext else {}
            if (
                isinstance(f_analysis, dict)
                and f_analysis.get("fraud_risk_score") is not None
            ):
                fraud_scores.append(float(f_analysis["fraud_risk_score"]))

            if doc.doc_type == DocType.RIB and doc.status in validated_statuses:
                ib = clean_iban_str(_val(payload, "iban"))
                if ib and ib not in rib_ibans:
                    rib_ibans.append(ib)
            elif (
                doc.doc_type == DocType.ATTESTATION and doc.status != DocStatus.REJECTED
            ):
                ed = _to_date(_val(payload, "expiry_date"))
                if ed is not None:
                    attestation_dates.append(ed)
            elif doc.doc_type == DocType.FACTURE and doc.status != DocStatus.REJECTED:
                ttc = _to_decimal(_val(payload, "amount_ttc"))
                if ttc is not None and ttc > Decimal("0"):
                    invoiced_ttc += ttc

            if include_details:
                doc_items.append(
                    {
                        "document_id": str(doc.id),
                        "filename": doc.filename,
                        "doc_type": dtype_str,
                        "status": doc.status.value,
                        "global_confidence": doc.global_confidence,
                        "fraud_risk_score": f_analysis.get("fraud_risk_score"),
                        "open_anomalies": len(unresolved),
                        "amount_ttc": _val(payload, "amount_ttc"),
                        "iban": _val(payload, "iban"),
                        "created_at": doc.created_at.isoformat(),
                    }
                )

        po_committed = sum(
            (
                Decimal(str(p.expected_amount_ttc))
                for p in b.purchase_orders
                if p.status == "OPEN"
            ),
            Decimal("0.00"),
        )
        has_po = len(b.purchase_orders) > 0 or doc_counts["BON_COMMANDE"] > 0
        has_rib = len(rib_ibans) > 0
        best_expiry = max(attestation_dates) if attestation_dates else None
        has_valid_att = best_expiry is not None and best_expiry >= self.reference_date
        has_expired_att = best_expiry is not None and best_expiry < self.reference_date
        has_tax_id = bool(b.tax_id and len(b.tax_id) in {14, 15})

        completeness = (
            (25.0 if has_tax_id else 0.0)
            + (25.0 if has_po else 0.0)
            + (25.0 if has_rib else 0.0)
            + (25.0 if has_valid_att else 0.0)
        )
        utilization_pct = (
            round(float((invoiced_ttc * Decimal("100")) / po_committed), 2)
            if po_committed > Decimal("0")
            else 0.0
        )
        avg_fraud = (
            round(sum(fraud_scores) / len(fraud_scores), 4) if fraud_scores else 0.0
        )
        max_fraud = max(fraud_scores) if fraud_scores else 0.0

        if max_fraud >= 0.65 or has_expired_att or open_anomalies >= 2:
            risk_tier = "HIGH"
        elif max_fraud >= 0.35 or open_anomalies == 1 or completeness < 50.0:
            risk_tier = "MEDIUM"
        else:
            risk_tier = "LOW"

        summary: dict[str, Any] = {
            "supplier_key": b.supplier_key,
            "canonical_name": b.canonical_name,
            "tax_id": b.tax_id,
            "name_aliases": sorted(b.aliases),
            "completeness_score": completeness,
            "has_active_po": has_po,
            "has_validated_rib": has_rib,
            "validated_ibans": rib_ibans,
            "has_valid_attestation": has_valid_att,
            "has_expired_attestation": has_expired_att,
            "latest_attestation_expiry": (
                best_expiry.isoformat() if best_expiry else None
            ),
            "po_total_committed_ttc": float(po_committed),
            "invoiced_total_ttc": float(invoiced_ttc),
            "po_budget_utilization_pct": utilization_pct,
            "document_counts": doc_counts,
            "open_anomalies_count": open_anomalies,
            "avg_fraud_risk_score": avg_fraud,
            "risk_tier": risk_tier,
        }
        if include_details:
            summary["purchase_orders"] = [
                {
                    "po_number": p.po_number,
                    "expected_amount_ttc": float(p.expected_amount_ttc),
                    "currency": p.currency,
                    "status": p.status,
                }
                for p in b.purchase_orders
            ]
            summary["documents"] = doc_items
        return summary

    def list_suppliers(self) -> list[dict[str, Any]]:
        buckets = self._build_buckets()
        profiles = [self._serialize_bucket(b, include_details=False) for b in buckets]
        return sorted(
            profiles,
            key=lambda p: (
                -p["open_anomalies_count"],
                -p["invoiced_total_ttc"],
                p["canonical_name"],
            ),
        )

    def get_supplier_dossier(self, supplier_key: str) -> Optional[dict[str, Any]]:
        target = supplier_key.strip().upper()
        for b in self._build_buckets():
            if (
                b.supplier_key.upper() == target
                or (b.tax_id and b.tax_id.upper() == target)
                or fuzz.WRatio(target.replace("-", " "), b.canonical_name) >= 90.0
            ):
                return self._serialize_bucket(b, include_details=True)
        return None
