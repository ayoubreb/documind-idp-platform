"""Moteur de règles déterministes de conformité Procure-to-Pay (R1–R5) & Modèle S_global (Section 6)."""

import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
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

AUTHORIZED_TVA_RATES = {
    Decimal("0"),
    Decimal("7"),
    Decimal("10"),
    Decimal("14"),
    Decimal("20"),
    Decimal("5.5"),
}


@dataclass
class ComplianceFinding:
    rule_code: str
    severity: Severity
    description: str


@dataclass
class ComplianceReport:
    findings: list[ComplianceFinding] = field(default_factory=list)
    matched_po_id: Optional[UUID] = None
    s_rules: float = 1.0
    p_crit: float = 0.0


def _val(extracted_data: dict[str, Any], key: str) -> Any:
    node = extracted_data.get(key)
    if isinstance(node, dict):
        return node.get("value")
    return node


def _to_decimal(raw: Any) -> Optional[Decimal]:
    if raw is None or raw == "":
        return None
    if isinstance(raw, Decimal):
        return raw
    try:
        cleaned = re.sub(r"[^\d.\-]", "", str(raw).replace(",", "."))
        return Decimal(cleaned) if cleaned else None
    except InvalidOperation:
        return None


def _to_date(raw: Any) -> Optional[date]:
    if raw is None or raw == "":
        return None
    if isinstance(raw, date):
        return raw
    try:
        return date.fromisoformat(str(raw).strip()[:10])
    except ValueError:
        return None


def _norm_str(raw: Any) -> str:
    return re.sub(r"\s+", " ", str(raw or "")).strip().upper()


def validate_iban_iso13616(iban: Optional[str]) -> bool:
    """R3 — Validation mathématique norme ISO 13616 (Modulo 97 == 1)."""
    if not iban:
        return False
    cleaned = re.sub(r"[\s\-]", "", str(iban)).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", cleaned):
        return False

    rearranged = cleaned[4:] + cleaned[:4]
    numeric_chars: list[str] = []
    for ch in rearranged:
        if ch.isdigit():
            numeric_chars.append(ch)
        else:
            numeric_chars.append(str(ord(ch) - ord("A") + 10))
    return int("".join(numeric_chars)) % 97 == 1


def validate_legal_tax_id(tax_id: Optional[str]) -> bool:
    """R5 — Validation regex ICE marocain (15 chiffres) ou SIRET français (14 chiffres)."""
    if not tax_id:
        return False
    cleaned = re.sub(r"\s+", "", str(tax_id))
    return bool(re.fullmatch(r"\d{14}|\d{15}", cleaned))


def compute_rules_score(findings: list[ComplianceFinding]) -> tuple[float, float]:
    """Calcule S_Rules dans [0, 1] et la pénalité critique P_crit (0.50 si >= 1 CRITICAL)."""
    n_crit = sum(1 for f in findings if f.severity == Severity.CRITICAL)
    n_med = sum(1 for f in findings if f.severity == Severity.MEDIUM)
    n_low = sum(1 for f in findings if f.severity == Severity.LOW)

    s_rules = max(0.0, 1.0 - (0.50 * n_crit + 0.20 * n_med + 0.05 * n_low))
    p_crit = 0.50 if n_crit > 0 else 0.0
    return round(s_rules, 4), p_crit


def compute_global_confidence(
    s_ocr: float,
    s_classif: float,
    s_llm: float,
    s_rules: float,
    has_critical: bool,
) -> float:
    """Étape 5 (Section 6.2) : S_global = max(0.0, 0.35*S_OCR + 0.20*S_Classif + 0.30*S_LLM + 0.15*S_Rules - P_crit)."""
    p_crit = 0.50 if has_critical else 0.0
    raw = (
        0.35 * max(0.0, min(1.0, s_ocr))
        + 0.20 * max(0.0, min(1.0, s_classif))
        + 0.30 * max(0.0, min(1.0, s_llm))
        + 0.15 * max(0.0, min(1.0, s_rules))
        - p_crit
    )
    return round(max(0.0, min(1.0, raw)), 4)


class ComplianceEngine:
    """Moteur d'évaluation des règles déterministes R1 à R5."""

    def __init__(
        self, db: Optional[Session] = None, reference_date: Optional[date] = None
    ) -> None:
        self.db = db
        self.reference_date = reference_date or date.today()

    def evaluate(
        self,
        doc_type: DocType | str,
        extracted_data: dict[str, Any],
        current_document_id: Optional[UUID] = None,
    ) -> ComplianceReport:
        dtype = doc_type.value if isinstance(doc_type, DocType) else str(doc_type)
        findings: list[ComplianceFinding] = []
        matched_po_id: Optional[UUID] = None

        if dtype in {"FACTURE", "BON_COMMANDE"}:
            self._check_r1_tva(extracted_data, findings)
            self._check_r1b_line_items(extracted_data, findings)

        if dtype == "FACTURE":
            self._check_r2_duplicate_invoice(
                extracted_data, current_document_id, findings
            )
            matched_po_id = self._check_r4_po_match(extracted_data, findings)

        if dtype in {"RIB", "FACTURE"}:
            self._check_r3_iban(dtype, extracted_data, findings)

        if dtype in {"ATTESTATION", "FACTURE", "BON_COMMANDE"}:
            self._check_r5_regulatory(dtype, extracted_data, findings)

        s_rules, p_crit = compute_rules_score(findings)
        return ComplianceReport(
            findings=findings,
            matched_po_id=matched_po_id,
            s_rules=s_rules,
            p_crit=p_crit,
        )

    def _check_r1_tva(
        self, data: dict[str, Any], findings: list[ComplianceFinding]
    ) -> None:
        """R1 — TVA_MISMATCH (CRITICAL) : |HT + TVA - TTC| <= 0.02 et cohérence taux TVA."""
        ht = _to_decimal(_val(data, "amount_ht"))
        tva = _to_decimal(_val(data, "amount_tva"))
        ttc = _to_decimal(_val(data, "amount_ttc"))
        tva_rate = _to_decimal(_val(data, "tva_rate"))

        if ht is None or tva is None or ttc is None:
            findings.append(
                ComplianceFinding(
                    rule_code="TVA_MISMATCH",
                    severity=Severity.CRITICAL,
                    description="Montants financiers incomplets (HT, TVA ou TTC absent).",
                )
            )
            return

        expected_ttc = ht + tva
        if abs(expected_ttc - ttc) > Decimal("0.02"):
            findings.append(
                ComplianceFinding(
                    rule_code="TVA_MISMATCH",
                    severity=Severity.CRITICAL,
                    description=(
                        f"HT ({ht:.2f}) + TVA ({tva:.2f}) = {expected_ttc:.2f} != TTC ({ttc:.2f})"
                    ),
                )
            )
            return

        if ht > Decimal("0"):
            if tva_rate is not None:
                normalized_rate = tva_rate.normalize()
                if normalized_rate not in {r.normalize() for r in AUTHORIZED_TVA_RATES}:
                    findings.append(
                        ComplianceFinding(
                            rule_code="TVA_MISMATCH",
                            severity=Severity.CRITICAL,
                            description=f"Taux de TVA non réglementaire détecté : {tva_rate}%.",
                        )
                    )
                    return
                expected_tva = (ht * tva_rate / Decimal("100")).quantize(
                    Decimal("0.01")
                )
                if abs(expected_tva - tva) > Decimal("0.05"):
                    findings.append(
                        ComplianceFinding(
                            rule_code="TVA_MISMATCH",
                            severity=Severity.CRITICAL,
                            description=(
                                f"Incohérence taux TVA ({tva_rate}%) : attendu {expected_tva:.2f}, lu {tva:.2f}."
                            ),
                        )
                    )
            else:
                effective_rate = (tva * Decimal("100") / ht).quantize(Decimal("0.1"))
                if not any(
                    abs(effective_rate - r) <= Decimal("0.2")
                    for r in AUTHORIZED_TVA_RATES
                ):
                    findings.append(
                        ComplianceFinding(
                            rule_code="TVA_MISMATCH",
                            severity=Severity.CRITICAL,
                            description=(
                                f"Taux implicite TVA ({effective_rate}%) hors barèmes légaux (0%, 7%, 10%, 14%, 20%)."
                            ),
                        )
                    )

    def _check_r1b_line_items(
        self, data: dict[str, Any], findings: list[ComplianceFinding]
    ) -> None:
        """R1b — LINE_ITEMS_MISMATCH (CRITICAL) : cohérence Qté × PU HT et somme des lignes vs Total HT."""
        raw_items = data.get("line_items")
        if not isinstance(raw_items, list) or not raw_items:
            return

        sum_lines = Decimal("0.00")
        parsed_count = 0
        for idx, item in enumerate(raw_items):
            if not isinstance(item, dict):
                continue
            qty = _to_decimal(item.get("quantity"))
            pu = _to_decimal(item.get("unit_price_ht"))
            line_tot = _to_decimal(item.get("line_total_ht"))
            if qty is None or pu is None or line_tot is None:
                continue

            parsed_count += 1
            expected_line = (qty * pu).quantize(Decimal("0.01"))
            if abs(expected_line - line_tot) > Decimal("0.05"):
                findings.append(
                    ComplianceFinding(
                        rule_code="LINE_ITEMS_MISMATCH",
                        severity=Severity.CRITICAL,
                        description=(
                            f"Incohérence arithmétique ligne #{idx + 1} ('{item.get('description', '')}') : "
                            f"Qté ({qty:.2f}) × PU HT ({pu:.2f}) = {expected_line:.2f} != {line_tot:.2f}."
                        ),
                    )
                )
            sum_lines += line_tot

        ht = _to_decimal(_val(data, "amount_ht"))
        if (
            parsed_count > 0
            and ht is not None
            and abs(sum_lines - ht) > Decimal("0.05")
        ):
            findings.append(
                ComplianceFinding(
                    rule_code="LINE_ITEMS_MISMATCH",
                    severity=Severity.CRITICAL,
                    description=(
                        f"Somme des lignes d'articles HT ({sum_lines:.2f}) divergente du Total HT déclaré ({ht:.2f})."
                    ),
                )
            )

    def _check_r2_duplicate_invoice(
        self,
        data: dict[str, Any],
        current_document_id: Optional[UUID],
        findings: list[ComplianceFinding],
    ) -> None:
        """R2 — DUPLICATE_INVOICE (CRITICAL) : doublon métier (vendor_name, invoice_number, amount_ttc)."""
        if self.db is None:
            return

        vendor = _norm_str(_val(data, "vendor_name"))
        inv_num = _norm_str(_val(data, "invoice_number"))
        ttc = _to_decimal(_val(data, "amount_ttc"))
        if not vendor or not inv_num or ttc is None:
            return

        stmt = (
            select(Document, Extraction)
            .join(Extraction, Extraction.document_id == Document.id)
            .where(Document.doc_type == DocType.FACTURE)
            .where(Document.status != DocStatus.REJECTED)
        )
        if current_document_id is not None:
            stmt = stmt.where(Document.id != current_document_id)

        for other_doc, other_ext in self.db.execute(stmt).all():
            payload = other_ext.validated_data or other_ext.extracted_data or {}
            o_vendor = _norm_str(_val(payload, "vendor_name"))
            o_inv = _norm_str(_val(payload, "invoice_number"))
            o_ttc = _to_decimal(_val(payload, "amount_ttc"))
            if (
                o_inv == inv_num
                and o_ttc is not None
                and abs(o_ttc - ttc) <= Decimal("0.01")
                and fuzz.WRatio(vendor, o_vendor) >= 90.0
            ):
                findings.append(
                    ComplianceFinding(
                        rule_code="DUPLICATE_INVOICE",
                        severity=Severity.CRITICAL,
                        description=(
                            f"Doublon métier détecté : la facture '{inv_num}' de '{vendor}' "
                            f"({ttc:.2f}) existe déjà (doc {other_doc.id})."
                        ),
                    )
                )
                return

    def _check_r3_iban(
        self, dtype: str, data: dict[str, Any], findings: list[ComplianceFinding]
    ) -> None:
        """R3 — INVALID_IBAN (CRITICAL) : clé Modulo 97 ISO 13616."""
        iban = _val(data, "iban")
        if dtype == "RIB" and not iban:
            findings.append(
                ComplianceFinding(
                    rule_code="INVALID_IBAN",
                    severity=Severity.CRITICAL,
                    description="IBAN absent sur un document de type RIB.",
                )
            )
            return

        if iban and not validate_iban_iso13616(str(iban)):
            findings.append(
                ComplianceFinding(
                    rule_code="INVALID_IBAN",
                    severity=Severity.CRITICAL,
                    description=f"IBAN '{iban}' invalide selon la norme ISO 13616 (Modulo 97 != 1).",
                )
            )

    def _check_r4_po_match(
        self, data: dict[str, Any], findings: list[ComplianceFinding]
    ) -> Optional[UUID]:
        """R4 — PO_AMOUNT_DIFF (CRITICAL / MEDIUM) : rapprochement PO + RapidFuzz >= 85% + tolérance 2%."""
        po_ref = _norm_str(_val(data, "po_reference"))
        if not po_ref:
            findings.append(
                ComplianceFinding(
                    rule_code="PO_AMOUNT_DIFF",
                    severity=Severity.MEDIUM,
                    description="Aucune référence de Bon de Commande (po_reference) mentionnée sur la facture.",
                )
            )
            return None

        if self.db is None:
            return None

        po = self.db.scalar(
            select(PurchaseOrder).where(PurchaseOrder.po_number == po_ref)
        )
        if po is None:
            findings.append(
                ComplianceFinding(
                    rule_code="PO_AMOUNT_DIFF",
                    severity=Severity.CRITICAL,
                    description=f"Bon de commande '{po_ref}' introuvable dans le référentiel purchase_orders.",
                )
            )
            return None

        vendor = _norm_str(_val(data, "vendor_name"))
        if vendor:
            similarity = fuzz.WRatio(vendor, _norm_str(po.vendor_name))
            if similarity < 85.0:
                findings.append(
                    ComplianceFinding(
                        rule_code="PO_AMOUNT_DIFF",
                        severity=Severity.CRITICAL,
                        description=(
                            f"Fournisseur facture ('{vendor}') divergent du PO '{po_ref}' "
                            f"('{po.vendor_name}', similarité RapidFuzz {similarity:.1f}% < 85%)."
                        ),
                    )
                )

        ttc = _to_decimal(_val(data, "amount_ttc"))
        expected = Decimal(str(po.expected_amount_ttc))
        if ttc is not None and expected > Decimal("0"):
            rel_diff = abs(ttc - expected) / expected
            if rel_diff > Decimal("0.02"):
                pct = (rel_diff * Decimal("100")).quantize(Decimal("0.01"))
                findings.append(
                    ComplianceFinding(
                        rule_code="PO_AMOUNT_DIFF",
                        severity=Severity.CRITICAL,
                        description=(
                            f"Écart montant TTC de {pct}% (> 2.00%) avec le PO '{po_ref}' "
                            f"(Facture: {ttc:.2f} vs PO: {expected:.2f})."
                        ),
                    )
                )

        return po.id

    def _check_r5_regulatory(
        self, dtype: str, data: dict[str, Any], findings: list[ComplianceFinding]
    ) -> None:
        """R5 — REGULATORY_EXPIRED (MEDIUM) : identifiant légal ICE/SIRET & date de validité."""
        tax_id = _val(data, "vendor_tax_id")
        if tax_id and not validate_legal_tax_id(str(tax_id)):
            findings.append(
                ComplianceFinding(
                    rule_code="REGULATORY_EXPIRED",
                    severity=Severity.MEDIUM,
                    description=(
                        f"Identifiant fiscal '{tax_id}' non conforme (attendu ICE 15 chiffres ou SIRET 14 chiffres)."
                    ),
                )
            )
        elif dtype == "ATTESTATION" and not tax_id:
            findings.append(
                ComplianceFinding(
                    rule_code="REGULATORY_EXPIRED",
                    severity=Severity.MEDIUM,
                    description="Identifiant légal (ICE/SIRET) absent sur l'attestation.",
                )
            )

        if dtype == "ATTESTATION":
            exp = _to_date(_val(data, "expiry_date"))
            if exp is None:
                findings.append(
                    ComplianceFinding(
                        rule_code="REGULATORY_EXPIRED",
                        severity=Severity.MEDIUM,
                        description="Date d'expiration absente ou illisible sur l'attestation de régularité.",
                    )
                )
            elif exp < self.reference_date:
                findings.append(
                    ComplianceFinding(
                        rule_code="REGULATORY_EXPIRED",
                        severity=Severity.MEDIUM,
                        description=(
                            f"Attestation expirée le {exp.isoformat()} "
                            f"(date de contrôle : {self.reference_date.isoformat()})."
                        ),
                    )
                )
