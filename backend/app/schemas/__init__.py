from app.schemas.api import (
    AdminThresholdUpdate,
    AnomalyItem,
    AuditLogRead,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentSummary,
    DocumentValidationRequest,
    ExtractionRead,
    KPIResponse,
    ProcessResponse,
    PurchaseOrderCreate,
    PurchaseOrderRead,
    TokenResponse,
    UploadResponse,
    UserCreate,
    UserRead,
    ValidationResponse,
)
from app.schemas.attestation import AttestationExtractionSchema
from app.schemas.common import ExtractedField, LineItemSchema, empty_field
from app.schemas.invoice import InvoiceExtractionSchema
from app.schemas.po import PurchaseOrderExtractionSchema
from app.schemas.rib import RibExtractionSchema

SCHEMA_BY_DOC_TYPE = {
    "FACTURE": InvoiceExtractionSchema,
    "BON_COMMANDE": PurchaseOrderExtractionSchema,
    "RIB": RibExtractionSchema,
    "ATTESTATION": AttestationExtractionSchema,
}

__all__ = [
    "AdminThresholdUpdate",
    "AnomalyItem",
    "AttestationExtractionSchema",
    "AuditLogRead",
    "DocumentDetailResponse",
    "DocumentListResponse",
    "DocumentSummary",
    "DocumentValidationRequest",
    "ExtractedField",
    "ExtractionRead",
    "InvoiceExtractionSchema",
    "KPIResponse",
    "LineItemSchema",
    "ProcessResponse",
    "PurchaseOrderCreate",
    "PurchaseOrderExtractionSchema",
    "PurchaseOrderRead",
    "RibExtractionSchema",
    "SCHEMA_BY_DOC_TYPE",
    "TokenResponse",
    "UploadResponse",
    "UserCreate",
    "UserRead",
    "ValidationResponse",
    "empty_field",
]
