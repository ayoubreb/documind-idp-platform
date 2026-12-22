import enum
import json
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import UserDefinedType

from app.core.database import Base


class PGVector(UserDefinedType):
    """Type SQL natif pgvector VECTOR(dim) sans dépendance obligatoire au wheel python pgvector."""

    cache_ok = True

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def get_col_spec(self, **_kw: Any) -> str:
        return f"VECTOR({self.dim})"

    def bind_processor(self, _dialect: Any):
        def process(value: Optional[list[float]]) -> Optional[str]:
            if value is None:
                return None
            return "[" + ",".join(f"{float(v):.6f}" for v in value) + "]"

        return process

    def result_processor(self, _dialect: Any, _coltype: Any):
        def process(value: Any) -> Optional[list[float]]:
            if value is None:
                return None
            if isinstance(value, list):
                return [float(v) for v in value]
            s = str(value).strip()
            if s.startswith("[") and s.endswith("]"):
                return [float(x) for x in json.loads(s)]
            return None

        return process


# Type JSON compatible PostgreSQL 16 (JSONB natif) et SQLite (tests unitaires/CI)
JSONBType = JSON().with_variant(JSONB(), "postgresql")
# Type Vectoriel 256d compatible pgvector/pgvector:pg16 (VECTOR(256)) et SQLite (JSON)
Vector256Type = JSON().with_variant(PGVector(256), "postgresql")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UserRole(str, enum.Enum):
    ADMIN = "ADMIN"
    ANALYST = "ANALYST"
    AUDITOR = "AUDITOR"
    SERVICE_N8N = "SERVICE_N8N"


class DocType(str, enum.Enum):
    FACTURE = "FACTURE"
    BON_COMMANDE = "BON_COMMANDE"
    RIB = "RIB"
    ATTESTATION = "ATTESTATION"
    AUTRE = "AUTRE"


class DocStatus(str, enum.Enum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    AUTO_VALIDATED = "AUTO_VALIDATED"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    VALIDATED = "VALIDATED"
    REJECTED = "REJECTED"


class Severity(str, enum.Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    CRITICAL = "CRITICAL"


class AuditAction(str, enum.Enum):
    AUTO_VALIDATE = "AUTO_VALIDATE"
    MANUAL_EDIT = "MANUAL_EDIT"
    APPROVE = "APPROVE"
    REJECT = "REJECT"


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    email: Mapped[str] = mapped_column(
        String(255), unique=True, nullable=False, index=True
    )
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    full_name: Mapped[str] = mapped_column(String(150), nullable=False)
    role: Mapped[UserRole] = mapped_column(
        Enum(UserRole, name="user_role_enum"),
        nullable=False,
        default=UserRole.ANALYST,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    documents: Mapped[list["Document"]] = relationship(back_populates="uploader")
    audit_logs: Mapped[list["AuditLog"]] = relationship(back_populates="user")


class PurchaseOrder(Base):
    __tablename__ = "purchase_orders"
    __table_args__ = (
        CheckConstraint(
            "expected_amount_ttc >= 0", name="ck_po_expected_amount_positive"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    po_number: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True
    )
    vendor_name: Mapped[str] = mapped_column(String(255), nullable=False)
    vendor_tax_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    expected_amount_ttc: Mapped[Decimal] = mapped_column(Numeric(12, 2), nullable=False)
    currency: Mapped[str] = mapped_column(String(3), nullable=False, default="MAD")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="OPEN")

    documents: Mapped[list["Document"]] = relationship(back_populates="matched_po")


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint(
            "classif_confidence IS NULL OR (classif_confidence >= 0.0 AND classif_confidence <= 1.0)",
            name="ck_doc_classif_conf",
        ),
        CheckConstraint(
            "global_confidence IS NULL OR (global_confidence >= 0.0 AND global_confidence <= 1.0)",
            name="ck_doc_global_conf",
        ),
        CheckConstraint(
            "processing_time_ms IS NULL OR processing_time_ms >= 0",
            name="ck_doc_proc_time",
        ),
        Index("idx_documents_status_type", "status", "doc_type"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    uploaded_by: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id"), nullable=False
    )
    matched_po_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("purchase_orders.id"), nullable=True
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    file_hash_sha256: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False
    )
    doc_type: Mapped[Optional[DocType]] = mapped_column(
        Enum(DocType, name="doc_type_enum"), nullable=True
    )
    classif_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    global_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    status: Mapped[DocStatus] = mapped_column(
        Enum(DocStatus, name="doc_status_enum"),
        nullable=False,
        default=DocStatus.PENDING,
    )
    processing_time_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    uploader: Mapped["User"] = relationship(back_populates="documents")
    matched_po: Mapped[Optional["PurchaseOrder"]] = relationship(
        back_populates="documents"
    )
    extractions: Mapped[list["Extraction"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="Extraction.created_at.desc()",
    )
    anomalies: Mapped[list["Anomaly"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="Anomaly.created_at.asc()",
    )
    audit_logs: Mapped[list["AuditLog"]] = relationship(
        back_populates="document",
        order_by="AuditLog.timestamp.desc()",
    )
    chunks: Mapped[list["DocumentChunk"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="DocumentChunk.chunk_index.asc()",
    )


class Extraction(Base):
    __tablename__ = "extractions"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    raw_ocr_text: Mapped[str] = mapped_column(Text, nullable=False)
    ocr_engine: Mapped[str] = mapped_column(String(32), nullable=False)
    extracted_data: Mapped[dict[str, Any]] = mapped_column(JSONBType, nullable=False)
    validated_data: Mapped[Optional[dict[str, Any]]] = mapped_column(
        JSONBType, nullable=True
    )
    fraud_analysis: Mapped[Optional[dict[str, Any]]] = mapped_column(
        JSONBType, nullable=True
    )
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    document: Mapped["Document"] = relationship(back_populates="extractions")


class Anomaly(Base):
    __tablename__ = "anomalies"
    __table_args__ = (Index("idx_anomalies_doc_sev", "document_id", "severity"),)

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    rule_code: Mapped[str] = mapped_column(String(48), nullable=False)
    severity: Mapped[Severity] = mapped_column(
        Enum(Severity, name="severity_enum"), nullable=False
    )
    description: Mapped[str] = mapped_column(Text, nullable=False)
    resolved: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    document: Mapped["Document"] = relationship(back_populates="anomalies")


class AuditLog(Base):
    __tablename__ = "audit_logs"
    __table_args__ = (Index("idx_audit_doc_time", "document_id", "timestamp"),)

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("documents.id", ondelete="RESTRICT"),
        nullable=False,
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("users.id"), nullable=False
    )
    action: Mapped[AuditAction] = mapped_column(
        Enum(AuditAction, name="audit_action_enum"), nullable=False
    )
    before_state: Mapped[Optional[dict[str, Any]]] = mapped_column(
        JSONBType, nullable=True
    )
    after_state: Mapped[dict[str, Any]] = mapped_column(JSONBType, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    document: Mapped["Document"] = relationship(back_populates="audit_logs")
    user: Mapped["User"] = relationship(back_populates="audit_logs")


class DocumentChunk(Base):
    """Segment vectorisé (256d) pour le dédoublonnage sémantique R2b et la recherche RAG Auditeur."""

    __tablename__ = "document_chunks"
    __table_args__ = (Index("idx_doc_chunks_doc_type", "document_id", "chunk_type"),)

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    chunk_type: Mapped[str] = mapped_column(
        String(32), nullable=False, default="DOCUMENT_SUMMARY"
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector256Type, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    document: Mapped["Document"] = relationship(back_populates="chunks")
