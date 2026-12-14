from pydantic import BaseModel, ConfigDict

from app.schemas.common import ExtractedField


class RibExtractionSchema(BaseModel):
    """Contrat strict Pydantic v2 pour la classe RIB."""

    model_config = ConfigDict(extra="forbid")

    account_holder: ExtractedField[str]
    bank_name: ExtractedField[str]
    iban: ExtractedField[str]
    bic: ExtractedField[str]
    rib_key: ExtractedField[str]
    domiciliation: ExtractedField[str]
    currency: ExtractedField[str]
