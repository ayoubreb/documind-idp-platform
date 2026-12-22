"""Point d'entrée FastAPI de la plateforme DocuMind AI (API, Prometheus & Inférence Rapide)."""

import logging
import sys
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

# Garantit la résolution de ai_pipeline/ et app/ quel que soit le répertoire courant
REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(BACKEND_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi import APIRouter, FastAPI  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from prometheus_client import REGISTRY, Counter  # noqa: E402
from prometheus_fastapi_instrumentator import Instrumentator  # noqa: E402
from sqlalchemy.exc import OperationalError  # noqa: E402

from ai_pipeline.classifier import (  # noqa: E402
    DocumentClassifier,
    get_default_classifier,
)
from app.core.config import settings  # noqa: E402
from app.core.seed import init_and_seed  # noqa: E402
from app.routers import analytics, auth, documents, mlops, rag, suppliers  # noqa: E402
from app.schemas.api import QuickClassifyRequest, QuickClassifyResponse  # noqa: E402

logger = logging.getLogger(__name__)


def _get_or_create_counter(
    name: str, documentation: str, labelnames: list[str]
) -> Counter:
    """Évite les erreurs de double enregistrement Prometheus lors de rechargements de module."""
    existing = REGISTRY._names_to_collectors.get(
        name
    ) or REGISTRY._names_to_collectors.get(f"{name}_total")
    if isinstance(existing, Counter):
        return existing
    return Counter(name, documentation, labelnames)


PREDICTIONS_COUNTER = _get_or_create_counter(
    "documind_predictions_total",
    "Nombre total de documents classifiés par classe prédite",
    ["classe"],
)
STP_ROUTING_COUNTER = _get_or_create_counter(
    "documind_stp_routing_total",
    "Nombre total de décisions de routage STP vs HITL",
    ["decision"],
)


@lru_cache(maxsize=1)
def load_cached_classifier() -> DocumentClassifier:
    """Charge et garde en mémoire le classifieur documentaire actif."""
    clf = get_default_classifier(settings.model_dir)
    clf.ensure_fitted()
    return clf


@asynccontextmanager
async def lifespan(_app: FastAPI):
    is_prod = settings.environment.strip().lower() == "production"
    if is_prod:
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
        try:
            init_and_seed()
        except OperationalError as exc:
            if is_prod:
                raise
            logger.warning(
                "Base SQL indisponible au démarrage (%s) ; mode dégradé sans seed.", exc
            )
    yield


app = FastAPI(
    title="DocuMind AI",
    version="2.0.0",
    description=(
        "Plateforme IDP & Conformité Achats Procure-to-Pay "
        "(Vision/OCR, Classification, LLM Pydantic v2, Règles R1–R9, HITL, Audit & MLOps)."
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

Instrumentator().instrument(app).expose(
    app, include_in_schema=True, tags=["monitoring"]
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


@app.get("/", tags=["system"])
def root() -> dict[str, str]:
    return {
        "service": "DocuMind AI",
        "status": "UP",
        "version": "2.0.0",
        "docs": "/docs",
        "metrics": "/metrics",
    }


@app.get("/health", tags=["system"])
def health() -> dict[str, Any]:
    try:
        clf = load_cached_classifier()
        return {
            "status": "UP",
            "version": "2.0.0",
            "model_loaded": True,
            "model_version": clf.model_version,
        }
    except Exception:
        return {
            "status": "DEGRADED",
            "version": "2.0.0",
            "model_loaded": False,
            "model_version": "unavailable",
        }


@app.post(
    "/api/v1/predict/classify",
    response_model=QuickClassifyResponse,
    tags=["mlops"],
)
def predict_classify(payload: QuickClassifyRequest) -> QuickClassifyResponse:
    """Inférence rapide sur texte OCR sans blocage VLM/OCR avec métriques Prometheus."""
    clf = load_cached_classifier()
    result = clf.predict(payload.text)
    stp_decision = (
        "STP"
        if (result.doc_type != "AUTRE" and result.confidence >= settings.stp_threshold)
        else "HITL"
    )
    PREDICTIONS_COUNTER.labels(classe=result.doc_type).inc()
    STP_ROUTING_COUNTER.labels(decision=stp_decision).inc()
    return QuickClassifyResponse(
        classe=result.doc_type,
        confidence=result.confidence,
        stp_decision=stp_decision,
        vendor_ice=payload.vendor_ice,
        model_version=result.model_version,
    )
