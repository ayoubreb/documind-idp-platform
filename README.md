# DocuMind AI — Intelligent Document Processing & Procure-to-Pay Compliance Platform

![CI](https://img.shields.io/github/actions/workflow/status/ayoubreb/documind-idp-platform/ci.yml?label=CI)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.33%2B-FF4B4B?logo=streamlit&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791?logo=postgresql&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

**DocuMind AI** automates ingestion, multimodal extraction, fraud detection, and compliance auditing for **Procure-to-Pay** supplier documents (**Invoices**, **Purchase Orders**, **Bank Details / RIB**, and **Tax & Social Compliance Certificates**).

It combines a **Computer Vision + OCR + Multimodal VLM/LLM pipeline** constrained by strict **Pydantic v2** schemas, deterministic & ML fraud checks (**R1–R9**, **Hybrid GBDT + IsolationForest + Exact SHAP**, **ELA Forensics**, **Supplier 360°**), an **Active Learning HITL** loop with **Split Conformal Prediction**, and a **pgvector Hybrid Audit RAG** assistant.

---

## Key Capabilities

- **Idempotent Ingestion (`ENF-05`) & Multi-Document PDF Splitting**: Multipart upload (`PDF/PNG/JPG <= 15 MB`) with streaming SHA-256 deduplication (`HTTP 409 Conflict`), plus page-level bundle splitting (`POST /api/v1/documents/split-upload`).
- **300 DPI Preprocessing & Spatial OCR**: PyMuPDF rasterization + OpenCV pipeline (`minAreaRect` deskew, `fastNlMeansDenoising`, `CLAHE`, morphological table detection) and switchable `OCREngine` (`Tesseract` / `PaddleOCR`) producing normalized `[x0, y0, x1, y1]` bounding boxes per page.
- **Multimodal VLM/LLM Structured Extraction (`ENF-06`)**: Strategy gateway supporting **Gemini 2.5 Flash Vision**, **Ollama (`qwen2.5vl:7b` / `qwen2.5:7b`)**, and an offline deterministic tabular parser (`RegexSpacyExtractor`), strictly validated by Pydantic v2 (`extra="forbid"`) with `line_items` extraction and bounding-box grounding.
- **Compliance & ML Fraud Engine (`R1–R9` + Exact SHAP)**:
  - `R1 / R1b`: `Decimal` TVA arithmetic (`|HT + TVA - TTC| <= 0.02`), legal TVA rates, and line-item reconciliation (`Qty * Unit Price = Line Total`, `Sum(Lines) = Total HT`).
  - `R2 / R2b`: Exact SQL duplicate invoice check + `pgvector` semantic duplicate check (`cosine >= 0.94` with matching amount or `RapidFuzz >= 88%`, protecting legitimate recurring monthly invoices).
  - `R3 / R4 / R4b / R5`: ISO 13616 Modulo-97 IBAN validation, Purchase Order matching (`RapidFuzz >= 85%`, `<= 2%` tolerance), cumulative PO overrun (invoice splitting), and ICE/SIRET + expiry verification.
  - `R6 / ML_FRAUD_RISK_HIGH`: Hybrid `GradientBoostingClassifier` + `IsolationForest` over 8 P2P risk features with **exact vectorized Shapley values (SHAP)** ($2^8 = 256$ coalitions).
  - `R7 / R8 — Supplier 360°`: Cross-document entity resolution detecting **IBAN/RIB swaps (BEC fraud)** and expired supplier attestations.
  - `R9 — Image & PDF Forensics`: OpenCV **Error Level Analysis (ELA)** heatmaps, embedded raster layer checks, suspicious PDF software metadata, and mixed-font financial line detection.
- **Active Learning & Conformal STP**: Dynamic vendor few-shot memory injected from HITL corrections, hot classifier retraining (`FeatureUnion` word + `char_wb` n-grams with 4-fold stratified CV), **Split Conformal Prediction** ($\alpha = 0.10$), and OCR confidence drift monitoring.
- **Hybrid Audit RAG (`pgvector` + SQL)**: Lightweight 256-dim `EmbeddingProvider` (Gemini `text-embedding-004`, Ollama `nomic-embed-text`, or offline TF-IDF/SVD) with HNSW indexing and `POST /api/v1/rag/query` returning verified excerpts and one-click HITL links.
- **Security & Immutable Audit (`ENF-01`, `ENF-02`, `ENF-04`)**: OAuth2 JWT Bearer tokens (HS256), `bcrypt` password hashing, strict RBAC (`ADMIN`, `ANALYST`, `AUDITOR`, `SERVICE_N8N`), login rate limiting, and append-only `audit_logs` (`before_state` / `after_state` JSONB snapshots).

---

## Repository Structure

```text
documind-ai/
├── docker-compose.yml                  # 4 isolated services (pgvector/pg16, backend, frontend, n8n)
├── .env.example                        # Environment configuration template
├── .dockerignore
├── .gitignore
├── pyproject.toml                      # Ruff & Pytest configuration
├── LICENSE                             # MIT License
├── CONTRIBUTING.md
├── SECURITY.md
├── .github/
│   ├── workflows/ci.yml                # GitHub Actions CI: Ruff, frontend compile, Pytest >= 80% cov
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── ISSUE_TEMPLATE/
├── ai_pipeline/                        # Vision, OCR, classification, extraction, forensics, embeddings
│   ├── preprocessing.py                # 300 DPI rasterization, OpenCV deskew/CLAHE, annotated previews
│   ├── ocr_engine.py                   # Tesseract & PaddleOCR wrappers with normalized bounding boxes
│   ├── classifier.py                   # Hybrid Word+Char TF-IDF + Calibrated LogReg + versioning
│   ├── splitter.py                     # Page-level multi-document PDF bundle splitting
│   ├── extractor.py                    # Multimodal VLM/LLM + tabular line_items + regex fallback
│   ├── forensics.py                    # OpenCV Error Level Analysis (ELA) & PDF structure/font forensics
│   └── embeddings.py                   # Lightweight 256d EmbeddingProvider (Gemini, Ollama, TF-IDF/SVD)
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── alembic.ini
│   ├── alembic/                        # schema_postgres16.sql, migrations (0001..0003) & PO seeding
│   └── app/
│       ├── main.py                     # FastAPI v2.0 entrypoint, CORS & startup seeding
│       ├── core/                       # config.py, database.py, security.py, seed.py
│       ├── models/                     # SQLAlchemy 2.0 entities (JSONB, UUID, PGVector)
│       ├── schemas/                    # Strict Pydantic v2 contracts (extra="forbid")
│       ├── routers/                    # auth.py, documents.py, analytics.py, suppliers.py, mlops.py, rag.py
│       └── services/                   # ingestion, compliance_engine, anomaly_ml, supplier_360, active_learning, rag_service, audit
├── frontend/                           # Decoupled 6-page Streamlit HITL & Audit UI (httpx only)
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── api_client.py
│   ├── ui.py                           # Editorial audit design system & theme helpers
│   ├── app.py                          # JWT login & control center
│   └── pages/                          # 1_Depot_Suivi, 2_Validation_HITL, 3_KPIs_Audit, 4_Fournisseurs_360, 5_Active_Learning_MLOps, 6_Assistant_RAG_Audit
├── n8n_workflows/                      # Exported n8n automation workflows (STP ingestion & SLA cron)
├── notebooks/                          # benchmark_evaluation.ipynb
└── tests/                              # Unit & E2E tests (schemas, compliance, RBAC, audit, vision, fraud/SHAP, active learning, RAG)
```

---

## Prerequisites

- **Option 1 (Recommended)**: [Docker Desktop](https://www.docker.com/products/docker-desktop/) with Docker Compose v2.
- **Option 2 (Local Python)**: Python `3.11+` and optionally [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) (`fra` + `eng` language packs).
- **Optional AI Backends**:
  - **Local Ollama**: [Install Ollama](https://ollama.com/download) and pull models (`ollama pull nomic-embed-text`, and `qwen2.5:7b` or `qwen2.5:1.5b` for 8 GB RAM CPU-only machines; optionally `qwen2.5vl:7b` for local VLM).
  - **Google Gemini Cloud**: Set `LLM_BACKEND=gemini`, `EMBEDDING_BACKEND=gemini`, and `GEMINI_API_KEY` in `.env`.
  - **100% Offline Deterministic Mode**: Set `LLM_BACKEND=regex` and `EMBEDDING_BACKEND=tfidf_svd` in `.env` (no external API or GPU required).

---

## How to Run the Project

### Option 1 — Docker Compose (Recommended)

1. **Create and configure `.env`**

   *Linux / macOS:*
   ```bash
   cp .env.example .env
   ```
   *Windows PowerShell:*
   ```powershell
   Copy-Item .env.example .env
   ```
   Open `.env` and set strong values for `POSTGRES_PASSWORD`, `JWT_SECRET_KEY`, and `N8N_ENCRYPTION_KEY`.
   > You can generate secure keys with:
   > `python -c "import secrets; print(secrets.token_hex(32))"`

2. **Build and start all 4 services (`postgres` with `pgvector`, `backend`, `frontend`, `n8n`)**

   ```bash
   docker compose up --build -d
   ```

3. **Verify service health**

   ```bash
   docker compose ps
   ```

4. **Stop the platform**

   ```bash
   docker compose down
   ```
   *(To also remove persistent volumes, run `docker compose down -v`.)*

---

### Option 2 — Local Development (Python `venv` + SQLite, without Docker)

#### Windows PowerShell

1. **Create a virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\pip.exe install -r backend\requirements.txt -r frontend\requirements.txt
   Copy-Item .env.example .env
   ```

2. **Start the FastAPI Backend (Terminal 1):**
   ```powershell
   $env:DATABASE_URL = "sqlite:///./documind_local.db"
   $env:OLLAMA_BASE_URL = "http://localhost:11434"
   .\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
   ```

3. **Start the Streamlit Frontend (Terminal 2):**
   ```powershell
   Set-Location frontend
   $env:API_BASE_URL = "http://127.0.0.1:8000/api/v1"
   ..\.venv\Scripts\streamlit.exe run app.py --server.port 8501
   ```

#### Linux / macOS

1. **Create a virtual environment and install dependencies:**
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r backend/requirements.txt -r frontend/requirements.txt
   cp .env.example .env
   ```

2. **Start the FastAPI Backend (Terminal 1):**
   ```bash
   DATABASE_URL="sqlite:///./documind_local.db" OLLAMA_BASE_URL="http://localhost:11434" \
     .venv/bin/uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
   ```

3. **Start the Streamlit Frontend (Terminal 2):**
   ```bash
   cd frontend
   API_BASE_URL="http://127.0.0.1:8000/api/v1" ../.venv/bin/streamlit run app.py --server.port 8501
   ```

---

## Service URLs & Demo Accounts

| Service | URL |
|---|---|
| **Streamlit UI (6 Modules: Upload, HITL, KPIs, Supplier 360°, MLOps, Audit RAG)** | http://localhost:8501 |
| **FastAPI REST API (Swagger / OpenAPI 3.1)** | http://localhost:8000/docs |
| **n8n Workflow Orchestrator** *(Docker Compose only)* | http://localhost:5678 |

### Default RBAC Demo Accounts (Seeded on Startup)

| Role | Email | Default Password | Scope |
|---|---|---|---|
| `ADMIN` | `admin@documind.ai` | `AdminDocuMind2026!` | Full access, user management, STP threshold, PO registry |
| `ANALYST` | `analyst@documind.ai` | `AnalystDocuMind2026!` | Upload, PDF split, AI processing, HITL validation, MLOps retrain |
| `AUDITOR` | `auditor@documind.ai` | `AuditorDocuMind2026!` | Read-only access, audit logs, CSV/JSON exports, Audit RAG chat |
| `SERVICE_N8N` | `n8n@documind.ai` | `N8nServiceDocuMind2026!` | Automated n8n ingestion & STP endpoints |

> **Security Note**: Override default credentials in production using `ADMIN_INITIAL_PASSWORD`, `ANALYST_INITIAL_PASSWORD`, `AUDITOR_INITIAL_PASSWORD`, and `N8N_INITIAL_PASSWORD` in `.env`. See [SECURITY.md](SECURITY.md).

---

## Running Tests, Linting & Database Migrations

```bash
# Static code analysis (Ruff)
.venv/bin/ruff check .              # Windows: .\.venv\Scripts\ruff.exe check .

# Full unit + E2E test suite with coverage (requires >= 80%)
.venv/bin/pytest --cov=backend/app tests/   # Windows: .\.venv\Scripts\pytest.exe --cov=backend/app tests/

# Run Alembic database migrations (when using PostgreSQL)
cd backend && ../.venv/bin/alembic upgrade head
```

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
