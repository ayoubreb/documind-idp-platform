"""Initialisation et seeding idempotent des comptes RBAC et Bons de Commande de référence."""

from decimal import Decimal

from sqlalchemy import inspect, select, text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import Base, SessionLocal, engine
from app.core.security import hash_password
from app.models.entities import PurchaseOrder, User, UserRole

DEFAULT_USERS = [
    (
        "admin@documind.ai",
        "admin_initial_password",
        "AdminDocuMind2026!",
        "Administrateur Plateforme",
        UserRole.ADMIN,
    ),
    (
        "analyst@documind.ai",
        "analyst_initial_password",
        "AnalystDocuMind2026!",
        "Analyste Back-Office",
        UserRole.ANALYST,
    ),
    (
        "auditor@documind.ai",
        "auditor_initial_password",
        "AuditorDocuMind2026!",
        "Auditeur Conformité",
        UserRole.AUDITOR,
    ),
    (
        "n8n@documind.ai",
        "n8n_initial_password",
        "N8nServiceDocuMind2026!",
        "Service Orchestrateur n8n",
        UserRole.SERVICE_N8N,
    ),
]

DEFAULT_PURCHASE_ORDERS = [
    (
        "PO-2026-0142",
        "ATLAS LOGISTIQUE SARL",
        "001548792000045",
        Decimal("14400.00"),
        "MAD",
    ),
    (
        "PO-2026-0143",
        "MAGHREB TECH SOLUTIONS SA",
        "002398114000089",
        Decimal("36000.00"),
        "MAD",
    ),
    (
        "PO-2026-0144",
        "CASABLANCA OFFICE SUPPLIES SARL",
        "001902345000012",
        Decimal("8400.00"),
        "MAD",
    ),
    (
        "PO-2026-0145",
        "SOPRA CONSEIL INDUSTRIE SAS",
        "41298765400021",
        Decimal("24000.00"),
        "EUR",
    ),
    (
        "PO-2026-0146",
        "ZENITH CLOUD INFRA SARL",
        "002871234000067",
        Decimal("60000.00"),
        "MAD",
    ),
    (
        "PO-2026-0147",
        "DELTA MAINTENANCE MAROC SARL",
        "001765432000033",
        Decimal("18000.00"),
        "MAD",
    ),
    (
        "PO-2026-0148",
        "EUROPA PACKAGING GROUP SAS",
        "52345678900018",
        Decimal("15600.00"),
        "EUR",
    ),
    (
        "PO-2026-0149",
        "HORIZON SECURITE PRIVEE SARL",
        "002114578000051",
        Decimal("28800.00"),
        "MAD",
    ),
]


def seed_database(db: Session) -> None:
    """Insère de manière idempotente les comptes RBAC et les bons de commande initiaux."""
    for email, password_setting, fallback_password, full_name, role in DEFAULT_USERS:
        existing_user = db.scalar(select(User).where(User.email == email))
        if existing_user is None:
            pwd = getattr(settings, password_setting) or fallback_password
            db.add(
                User(
                    email=email,
                    hashed_password=hash_password(pwd),
                    full_name=full_name,
                    role=role,
                )
            )

    for po_number, vendor_name, tax_id, amount_ttc, currency in DEFAULT_PURCHASE_ORDERS:
        existing_po = db.scalar(
            select(PurchaseOrder).where(PurchaseOrder.po_number == po_number)
        )
        if existing_po is None:
            db.add(
                PurchaseOrder(
                    po_number=po_number,
                    vendor_name=vendor_name,
                    vendor_tax_id=tax_id,
                    expected_amount_ttc=amount_ttc,
                    currency=currency,
                    status="OPEN",
                )
            )

    db.commit()


def _ensure_pgvector_extension() -> None:
    """Active l'extension pgvector sur PostgreSQL 16 avant la création des tables."""
    if engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))


def _ensure_schema_columns() -> None:
    """Garantit la migration douce sans perte de données des nouvelles colonnes et index HNSW."""
    inspector = inspect(engine)
    if "extractions" in inspector.get_table_names():
        existing_cols = {col["name"] for col in inspector.get_columns("extractions")}
        if "fraud_analysis" not in existing_cols:
            col_type = "JSONB" if engine.dialect.name == "postgresql" else "JSON"
            with engine.begin() as conn:
                conn.execute(
                    text(
                        f"ALTER TABLE extractions ADD COLUMN fraud_analysis {col_type}"
                    )
                )

    if (
        engine.dialect.name == "postgresql"
        and "document_chunks" in inspector.get_table_names()
    ):
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS idx_doc_chunks_embedding_hnsw "
                    "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
                )
            )


def init_and_seed() -> None:
    _ensure_pgvector_extension()
    Base.metadata.create_all(bind=engine)
    _ensure_schema_columns()
    with SessionLocal() as db:
        seed_database(db)
