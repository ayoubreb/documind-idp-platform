from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import ExtractedField, LineItemSchema


class InvoiceExtractionSchema(BaseModel):
    """Contrat strict Pydantic v2 pour la classe FACTURE (Section 4.3 + Lignes d'articles Vision)."""

    model_config = ConfigDict(extra="forbid")

    invoice_number: ExtractedField[str]
    issue_date: ExtractedField[date]
    due_date: ExtractedField[date]
    vendor_name: ExtractedField[str]
    vendor_tax_id: ExtractedField[str]  # ICE (15 chiffres) ou SIRET (14 chiffres)
    po_reference: ExtractedField[str]  # Référence Bon de Commande pour rapprochement
    amount_ht: ExtractedField[Decimal]
    tva_rate: ExtractedField[Decimal]
    amount_tva: ExtractedField[Decimal]
    amount_ttc: ExtractedField[Decimal]
    currency: ExtractedField[str]
    iban: ExtractedField[str]
    line_items: list[LineItemSchema] = Field(
        default_factory=list,
        description="Lignes de facturation extraites du tableau du document",
    )


__all__ = ["ExtractedField", "InvoiceExtractionSchema", "LineItemSchema"]
