from datetime import date

from pydantic import BaseModel, ConfigDict

from app.schemas.common import ExtractedField


class AttestationExtractionSchema(BaseModel):
    """Contrat strict Pydantic v2 pour la classe ATTESTATION."""

    model_config = ConfigDict(extra="forbid")

    attestation_type: ExtractedField[str]
    certificate_number: ExtractedField[str]
    vendor_name: ExtractedField[str]
    vendor_tax_id: ExtractedField[str]
    issuing_authority: ExtractedField[str]
    issue_date: ExtractedField[date]
    expiry_date: ExtractedField[date]
