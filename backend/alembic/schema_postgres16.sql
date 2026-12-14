-- DDL PostgreSQL 16 + pgvector — Schéma relationnel, JSONB, index GIN & HNSW (Section 4.2 & Chantier 4)
CREATE EXTENSION IF NOT EXISTS "pgcrypto";
CREATE EXTENSION IF NOT EXISTS "vector";

CREATE TYPE user_role_enum AS ENUM ('ADMIN', 'ANALYST', 'AUDITOR', 'SERVICE_N8N');
CREATE TYPE doc_type_enum AS ENUM ('FACTURE', 'BON_COMMANDE', 'RIB', 'ATTESTATION', 'AUTRE');
CREATE TYPE doc_status_enum AS ENUM ('PENDING', 'PROCESSING', 'AUTO_VALIDATED', 'NEEDS_REVIEW', 'VALIDATED', 'REJECTED');
CREATE TYPE severity_enum AS ENUM ('LOW', 'MEDIUM', 'CRITICAL');
CREATE TYPE audit_action_enum AS ENUM ('AUTO_VALIDATE', 'MANUAL_EDIT', 'APPROVE', 'REJECT');

CREATE TABLE users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email VARCHAR(255) UNIQUE NOT NULL,
    hashed_password VARCHAR(255) NOT NULL,
    full_name VARCHAR(150) NOT NULL,
    role user_role_enum NOT NULL DEFAULT 'ANALYST',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE purchase_orders (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    po_number VARCHAR(64) UNIQUE NOT NULL,
    vendor_name VARCHAR(255) NOT NULL,
    vendor_tax_id VARCHAR(32),
    expected_amount_ttc NUMERIC(12, 2) NOT NULL CHECK (expected_amount_ttc >= 0),
    currency CHAR(3) NOT NULL DEFAULT 'MAD',
    status VARCHAR(32) NOT NULL DEFAULT 'OPEN'
);

CREATE TABLE documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    uploaded_by UUID NOT NULL REFERENCES users(id),
    matched_po_id UUID REFERENCES purchase_orders(id),
    filename VARCHAR(255) NOT NULL,
    file_path TEXT NOT NULL,
    file_hash_sha256 CHAR(64) UNIQUE NOT NULL,
    doc_type doc_type_enum,
    classif_confidence REAL CHECK (classif_confidence BETWEEN 0.0 AND 1.0),
    global_confidence REAL CHECK (global_confidence BETWEEN 0.0 AND 1.0),
    status doc_status_enum NOT NULL DEFAULT 'PENDING',
    processing_time_ms INTEGER CHECK (processing_time_ms >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE extractions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    raw_ocr_text TEXT NOT NULL,
    ocr_engine VARCHAR(32) NOT NULL,
    extracted_data JSONB NOT NULL,
    validated_data JSONB,
    fraud_analysis JSONB,
    model_version VARCHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE anomalies (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    rule_code VARCHAR(48) NOT NULL,
    severity severity_enum NOT NULL,
    description TEXT NOT NULL,
    resolved BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE audit_logs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE RESTRICT,
    user_id UUID NOT NULL REFERENCES users(id),
    action audit_action_enum NOT NULL,
    before_state JSONB,
    after_state JSONB NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Indexation haute performance (requêtes JSONB & filtres dashboard)
CREATE INDEX idx_documents_status_type ON documents(status, doc_type);
CREATE INDEX idx_extractions_gin ON extractions USING GIN (extracted_data jsonb_path_ops);
CREATE INDEX idx_anomalies_doc_sev ON anomalies(document_id, severity) WHERE resolved = FALSE;
CREATE INDEX idx_audit_doc_time ON audit_logs(document_id, timestamp DESC);

CREATE OR REPLACE FUNCTION prevent_audit_log_mutation()
RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'audit_logs is append-only';
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER audit_logs_append_only_update
BEFORE UPDATE ON audit_logs
FOR EACH ROW EXECUTE FUNCTION prevent_audit_log_mutation();

CREATE TRIGGER audit_logs_append_only_delete
BEFORE DELETE ON audit_logs
FOR EACH ROW EXECUTE FUNCTION prevent_audit_log_mutation();

CREATE TABLE document_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL DEFAULT 0,
    chunk_type VARCHAR(32) NOT NULL DEFAULT 'DOCUMENT_SUMMARY',
    content TEXT NOT NULL,
    embedding_model VARCHAR(64) NOT NULL,
    embedding VECTOR(256) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_doc_chunks_doc_type ON document_chunks(document_id, chunk_type);
CREATE INDEX idx_doc_chunks_embedding_hnsw ON document_chunks USING hnsw (embedding vector_cosine_ops);
