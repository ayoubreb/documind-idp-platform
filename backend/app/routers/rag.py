"""Routes REST de Recherche Sémantique & Assistant Chat RAG Auditeur (/api/v1/rag)."""

from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import require_roles
from app.models.entities import User, UserRole
from app.schemas.api import RAGQueryRequest, RAGQueryResponse
from app.services.rag_service import HybridAuditRAGService

router = APIRouter(prefix="/rag", tags=["rag-auditor"])


@router.post("/query", response_model=RAGQueryResponse)
def query_audit_rag(
    payload: RAGQueryRequest,
    _user: User = Depends(
        require_roles([UserRole.AUDITOR, UserRole.ANALYST, UserRole.ADMIN])
    ),
    db: Session = Depends(get_db),
) -> RAGQueryResponse:
    """Interroge la base documentaire par recherche hybride (filtres SQL + embeddings vectoriels) avec citations vérifiées."""
    return HybridAuditRAGService(db).query(payload)


@router.post("/reindex")
def reindex_vector_chunks(
    _user: User = Depends(require_roles([UserRole.ANALYST, UserRole.ADMIN])),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Force la ré-indexation vectorielle de tous les dossiers traités."""
    return HybridAuditRAGService(db).reindex_all_documents()
