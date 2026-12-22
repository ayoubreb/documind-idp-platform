from datetime import datetime
from decimal import Decimal
from typing import Any, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from app.models.entities import AuditAction, DocStatus, DocType, Severity, UserRole


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: UserRole


class UserCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    password: str = Field(..., min_length=8)
    full_name: str = Field(..., min_length=2, max_length=150)
    role: UserRole = UserRole.ANALYST


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: str
    full_name: str
    role: UserRole
    created_at: datetime


class AdminThresholdUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stp_threshold: float = Field(..., ge=0.50, le=0.99)


class PurchaseOrderCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    po_number: str = Field(..., min_length=2, max_length=64)
    vendor_name: str = Field(..., min_length=2, max_length=255)
    vendor_tax_id: Optional[str] = Field(default=None, max_length=32)
    expected_amount_ttc: Decimal = Field(..., ge=Decimal("0.00"))
    currency: str = Field("MAD", min_length=3, max_length=3)
    status: str = "OPEN"


class PurchaseOrderRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    po_number: str
    vendor_name: str
    vendor_tax_id: Optional[str] = None
    expected_amount_ttc: Decimal
    currency: str
    status: str


class UploadResponse(BaseModel):
    document_id: UUID
    filename: str
    sha256: str
    status: DocStatus


class AnomalyItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: Optional[UUID] = None
    rule_code: str
    severity: Severity
    description: str
    resolved: bool = False


class ProcessResponse(BaseModel):
    """Contrat JSON exact consommé par n8n et Streamlit (Section 7.1)."""

    document_id: UUID
    doc_type: DocType
    classification_confidence: float
    global_confidence: float
    status: DocStatus
    processing_time_ms: int
    extracted_data: dict[str, Any]
    anomalies: list[AnomalyItem]
    review_url: str
    fraud_analysis: Optional[dict[str, Any]] = None


class DocumentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    file_hash_sha256: str
    doc_type: Optional[DocType] = None
    classif_confidence: Optional[float] = None
    global_confidence: Optional[float] = None
    status: DocStatus
    processing_time_ms: Optional[int] = None
    anomaly_count: int = 0
    critical_anomaly_count: int = 0
    vendor_name: Optional[str] = None
    created_at: datetime


class DocumentListResponse(BaseModel):
    total: int
    page: int
    limit: int
    items: list[DocumentSummary]


class ExtractionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    raw_ocr_text: str
    ocr_engine: str
    extracted_data: dict[str, Any]
    validated_data: Optional[dict[str, Any]] = None
    fraud_analysis: Optional[dict[str, Any]] = None
    model_version: str
    created_at: datetime


class AuditLogRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    document_id: UUID
    user_id: UUID
    user_email: Optional[str] = None
    action: AuditAction
    before_state: Optional[dict[str, Any]] = None
    after_state: dict[str, Any]
    timestamp: datetime


class DocumentDetailResponse(BaseModel):
    document: DocumentSummary
    extraction: Optional[ExtractionRead] = None
    anomalies: list[AnomalyItem]
    preview_url: str
    audit_history: list[AuditLogRead]


class DocumentValidationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    validated_data: dict[str, Any]
    resolved_anomaly_ids: list[UUID] = Field(default_factory=list)
    decision: Literal["VALIDATED", "REJECTED"]
    corrected_doc_type: Optional[DocType] = None


class ValidationResponse(BaseModel):
    document_id: UUID
    status: DocStatus
    audit_log_id: UUID


class KPIResponse(BaseModel):
    total_documents: int
    processed_documents: int
    stp_count: int
    hitl_count: int
    stp_rate: float
    hitl_rate: float
    avg_latency_ms: float
    anomaly_breakdown: dict[str, int]
    doc_type_breakdown: dict[str, int]
    status_breakdown: dict[str, int]
    accuracy_pre_post_hitl: float


class RAGQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=2, max_length=1000)
    vendor: Optional[str] = None
    doc_type: Optional[DocType] = None
    status: Optional[DocStatus] = None
    has_anomaly: Optional[bool] = None
    rule_code: Optional[str] = None
    min_amount_ttc: Optional[Decimal] = None
    max_amount_ttc: Optional[Decimal] = None
    top_k: int = Field(default=5, ge=1, le=20)


class RAGCitation(BaseModel):
    source_index: int
    document_id: UUID
    filename: str
    doc_type: Optional[DocType] = None
    status: DocStatus
    vendor_name: Optional[str] = None
    amount_ttc: Optional[str] = None
    currency: Optional[str] = None
    anomalies: list[str] = Field(default_factory=list)
    chunk_type: str
    exact_excerpt: str
    similarity_score: float
    review_url: str


class RAGQueryResponse(BaseModel):
    query: str
    answer: str
    citations: list[RAGCitation]
    matched_documents_count: int
    embedding_model: str
    generation_mode: str
    applied_filters: dict[str, Any]


class QuickClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=3, max_length=50000)
    vendor_ice: Optional[str] = Field(default=None, max_length=32)


class QuickClassifyResponse(BaseModel):
    classe: str
    confidence: float
    stp_decision: Literal["STP", "HITL"]
    vendor_ice: Optional[str] = None
    model_version: str
