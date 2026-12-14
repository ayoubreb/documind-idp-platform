from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import ExtractedField, LineItemSchema


class PurchaseOrderExtractionSchema(BaseModel):
    """Contrat strict Pydantic v2 pour la classe BON_COMMANDE (+ Lignes d'articles Vision)."""

    model_config = ConfigDict(extra="forbid")

    po_number: ExtractedField[str]
    issue_date: ExtractedField[date]
    delivery_date: ExtractedField[date]
    vendor_name: ExtractedField[str]
    vendor_tax_id: ExtractedField[str]
    buyer_name: ExtractedField[str]
    amount_ht: ExtractedField[Decimal]
    tva_rate: ExtractedField[Decimal]
    amount_tva: ExtractedField[Decimal]
    amount_ttc: ExtractedField[Decimal]
    currency: ExtractedField[str]
    line_items: list[LineItemSchema] = Field(
        default_factory=list,
        description="Lignes de commande extraites du tableau du document",
    )
