from decimal import Decimal
from typing import Generic, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

T = TypeVar("T")


def _validate_normalized_bbox(bbox: Optional[list[float]]) -> Optional[list[float]]:
    if bbox is None:
        return None
    if len(bbox) != 4:
        raise ValueError(
            "bbox doit contenir exactement 4 coordonnées [x0, y0, x1, y1]."
        )
    clamped = [round(max(0.0, min(1.0, float(c))), 4) for c in bbox]
    if clamped[2] < clamped[0]:
        clamped[0], clamped[2] = clamped[2], clamped[0]
    if clamped[3] < clamped[1]:
        clamped[1], clamped[3] = clamped[3], clamped[1]
    return clamped


class ExtractedField(BaseModel, Generic[T]):
    """Encapsule chaque champ extrait avec sa confiance, sa preuve OCR et sa boîte englobante normalisée."""

    model_config = ConfigDict(extra="forbid")

    value: Optional[T] = Field(
        None, description="Valeur normalisée ou null si absente du document"
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Score agrégé OCR + VLM/LLM"
    )
    source_quote: Optional[str] = Field(
        None, description="Extrait brut OCR/VLM justifiant la valeur"
    )
    bbox: Optional[list[float]] = Field(
        default=None,
        description="Coordonnées normalisées [x0, y0, x1, y1] dans [0, 1] sur la page",
    )
    page: Optional[int] = Field(
        default=None,
        ge=0,
        description="Indice 0-based de la page contenant le champ",
    )

    @field_validator("bbox")
    @classmethod
    def _check_bbox(cls, v: Optional[list[float]]) -> Optional[list[float]]:
        return _validate_normalized_bbox(v)


class LineItemSchema(BaseModel):
    """Ligne d'article tabulaire extraite d'une Facture ou d'un Bon de Commande."""

    model_config = ConfigDict(extra="forbid")

    description: str = Field(
        ..., min_length=1, description="Désignation de l'article ou prestation"
    )
    quantity: Decimal = Field(..., description="Quantité facturée ou commandée")
    unit_price_ht: Decimal = Field(..., description="Prix unitaire Hors Taxes")
    tva_rate: Optional[Decimal] = Field(
        default=None, description="Taux de TVA de la ligne (%)"
    )
    line_total_ht: Decimal = Field(
        ..., description="Montant total HT de la ligne (Qté × PU HT)"
    )
    confidence: float = Field(
        default=0.90, ge=0.0, le=1.0, description="Score de confiance de la ligne"
    )
    source_quote: Optional[str] = Field(
        default=None, description="Segment source de la ligne"
    )
    bbox: Optional[list[float]] = Field(
        default=None,
        description="Coordonnées normalisées [x0, y0, x1, y1] de la ligne dans [0, 1]",
    )
    page: Optional[int] = Field(
        default=0, ge=0, description="Indice 0-based de la page"
    )

    @field_validator("bbox")
    @classmethod
    def _check_bbox(cls, v: Optional[list[float]]) -> Optional[list[float]]:
        return _validate_normalized_bbox(v)


def empty_field() -> ExtractedField:
    """Construit un champ absent (null) avec confiance neutre."""
    return ExtractedField(value=None, confidence=0.0, source_quote=None)
