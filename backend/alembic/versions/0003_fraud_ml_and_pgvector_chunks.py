"""Add fraud_analysis JSONB and document_chunks pgvector table

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-14
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from app.models.entities import PGVector

revision: str = "0003"
down_revision: Union[str, None] = "0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

jsonb_type = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")
vector_type = sa.JSON().with_variant(PGVector(256), "postgresql")


def upgrade() -> None:
    bind = op.get_bind()
    is_pg = bind.dialect.name == "postgresql"
    if is_pg:
        op.execute("CREATE EXTENSION IF NOT EXISTS vector;")

    op.add_column(
        "extractions",
        sa.Column("fraud_analysis", jsonb_type, nullable=True),
    )

    op.create_table(
        "document_chunks",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "document_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("chunk_index", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "chunk_type",
            sa.String(32),
            nullable=False,
            server_default="DOCUMENT_SUMMARY",
        ),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding_model", sa.String(64), nullable=False),
        sa.Column("embedding", vector_type, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_index("idx_doc_chunks_document_id", "document_chunks", ["document_id"])
    op.create_index("idx_doc_chunks_doc_type", "document_chunks", ["document_id", "chunk_type"])
    if is_pg:
        op.execute(
            "CREATE INDEX IF NOT EXISTS idx_doc_chunks_embedding_hnsw "
            "ON document_chunks USING hnsw (embedding vector_cosine_ops);"
        )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute("DROP INDEX IF EXISTS idx_doc_chunks_embedding_hnsw;")
    op.drop_index("idx_doc_chunks_doc_type", table_name="document_chunks")
    op.drop_index("idx_doc_chunks_document_id", table_name="document_chunks")
    op.drop_table("document_chunks")
    op.drop_column("extractions", "fraud_analysis")
