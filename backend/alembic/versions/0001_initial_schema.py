"""Initial schema DocuMind AI (PostgreSQL 16 JSONB/GIN + cross-dialect fallback)

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-10
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

jsonb_type = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    bind = op.get_bind()
    is_pg = bind.dialect.name == "postgresql"
    if is_pg:
        op.execute('CREATE EXTENSION IF NOT EXISTS "pgcrypto";')

    user_role_enum = sa.Enum(
        "ADMIN", "ANALYST", "AUDITOR", "SERVICE_N8N", name="user_role_enum"
    )
    doc_type_enum = sa.Enum(
        "FACTURE", "BON_COMMANDE", "RIB", "ATTESTATION", "AUTRE", name="doc_type_enum"
    )
    doc_status_enum = sa.Enum(
        "PENDING",
        "PROCESSING",
        "AUTO_VALIDATED",
        "NEEDS_REVIEW",
        "VALIDATED",
        "REJECTED",
        name="doc_status_enum",
    )
    severity_enum = sa.Enum("LOW", "MEDIUM", "CRITICAL", name="severity_enum")
    audit_action_enum = sa.Enum(
        "AUTO_VALIDATE", "MANUAL_EDIT", "APPROVE", "REJECT", name="audit_action_enum"
    )

    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("email", sa.String(255), nullable=False, unique=True),
        sa.Column("hashed_password", sa.String(255), nullable=False),
        sa.Column("full_name", sa.String(150), nullable=False),
        sa.Column("role", user_role_enum, nullable=False, server_default="ANALYST"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )

    op.create_table(
        "purchase_orders",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("po_number", sa.String(64), nullable=False, unique=True),
        sa.Column("vendor_name", sa.String(255), nullable=False),
        sa.Column("vendor_tax_id", sa.String(32), nullable=True),
        sa.Column("expected_amount_ttc", sa.Numeric(12, 2), nullable=False),
        sa.Column("currency", sa.String(3), nullable=False, server_default="MAD"),
        sa.Column("status", sa.String(32), nullable=False, server_default="OPEN"),
        sa.CheckConstraint("expected_amount_ttc >= 0", name="ck_po_expected_amount_positive"),
    )

    op.create_table(
        "documents",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("uploaded_by", sa.Uuid(as_uuid=True), sa.ForeignKey("users.id"), nullable=False),
        sa.Column(
            "matched_po_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("purchase_orders.id"),
            nullable=True,
        ),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("file_path", sa.Text(), nullable=False),
        sa.Column("file_hash_sha256", sa.String(64), nullable=False, unique=True),
        sa.Column("doc_type", doc_type_enum, nullable=True),
        sa.Column("classif_confidence", sa.Float(), nullable=True),
        sa.Column("global_confidence", sa.Float(), nullable=True),
        sa.Column("status", doc_status_enum, nullable=False, server_default="PENDING"),
        sa.Column("processing_time_ms", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index("idx_documents_status_type", "documents", ["status", "doc_type"])

    op.create_table(
        "extractions",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "document_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("raw_ocr_text", sa.Text(), nullable=False),
        sa.Column("ocr_engine", sa.String(32), nullable=False),
        sa.Column("extracted_data", jsonb_type, nullable=False),
        sa.Column("validated_data", jsonb_type, nullable=True),
        sa.Column("model_version", sa.String(64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    if is_pg:
        op.execute(
            "CREATE INDEX idx_extractions_gin ON extractions USING GIN (extracted_data jsonb_path_ops);"
        )

    op.create_table(
        "anomalies",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "document_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("rule_code", sa.String(48), nullable=False),
        sa.Column("severity", severity_enum, nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("resolved", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index("idx_anomalies_doc_sev", "anomalies", ["document_id", "severity"])

    op.create_table(
        "audit_logs",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "document_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("user_id", sa.Uuid(as_uuid=True), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("action", audit_action_enum, nullable=False),
        sa.Column("before_state", jsonb_type, nullable=True),
        sa.Column("after_state", jsonb_type, nullable=False),
        sa.Column(
            "timestamp",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index("idx_audit_doc_time", "audit_logs", ["document_id", "timestamp"])


def downgrade() -> None:
    op.drop_table("audit_logs")
    op.drop_table("anomalies")
    op.drop_table("extractions")
    op.drop_table("documents")
    op.drop_table("purchase_orders")
    op.drop_table("users")
