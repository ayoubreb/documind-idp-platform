"""Point d'entrée FastAPI de la plateforme DocuMind AI."""

from contextlib import asynccontextmanager
from pathlib import Path
import sys

# Garantit la résolution de ai_pipeline/ quel que soit le répertoire courant
REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(BACKEND_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi import APIRouter, FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from app.core.seed import init_and_seed  # noqa: E402
from app.core.config import settings  # noqa: E402
from app.routers import analytics, auth, documents, mlops, rag, suppliers  # noqa: E402


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if settings.environment.strip().lower() == "production":
        if settings.jwt_secret_key.startswith("documind_dev_"):
            raise RuntimeError("JWT_SECRET_KEY doit être configuré en production.")
        if "change_me" in settings.database_url:
            raise RuntimeError("DATABASE_URL doit être configuré en production.")
        missing_seed_passwords = [
            name
            for name, value in (
                ("ADMIN_INITIAL_PASSWORD", settings.admin_initial_password),
                ("ANALYST_INITIAL_PASSWORD", settings.analyst_initial_password),
                ("AUDITOR_INITIAL_PASSWORD", settings.auditor_initial_password),
                ("N8N_INITIAL_PASSWORD", settings.n8n_initial_password),
            )
            if not value
        ]
        if missing_seed_passwords:
            raise RuntimeError(
                "Les mots de passe initiaux suivants doivent être configurés en production: "
                + ", ".join(missing_seed_passwords)
            )
    if settings.auto_seed_on_startup:
        init_and_seed()
    yield


app = FastAPI(
    title="DocuMind AI",
    version="2.0.0",
    description=(
        "Plateforme IDP & Conformité Achats Procure-to-Pay "
        "(Vision/OCR, Classification, LLM Pydantic v2, Règles R1–R6, HITL & Audit)."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in settings.cors_allow_origins.split(",")
        if origin.strip()
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

api_v1 = APIRouter(prefix="/api/v1")
api_v1.include_router(auth.router)
api_v1.include_router(auth.admin_router)
api_v1.include_router(documents.router)
api_v1.include_router(analytics.router)
api_v1.include_router(suppliers.router)
api_v1.include_router(mlops.router)
api_v1.include_router(rag.router)
app.include_router(api_v1)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok", "version": "2.0.0"}
