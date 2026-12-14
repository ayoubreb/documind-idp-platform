"""Service de journalisation d'audit immuable (ENF-04 : table audit_logs append-only)."""

from typing import Any, Optional
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.entities import AuditAction, AuditLog, User


class AuditService:
    """Enregistre et restitue les snapshots JSONB before_state / after_state sans mutation possible."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def log_decision(
        self,
        document_id: UUID,
        user_id: UUID,
        action: AuditAction,
        before_state: Optional[dict[str, Any]],
        after_state: dict[str, Any],
    ) -> AuditLog:
        entry = AuditLog(
            document_id=document_id,
            user_id=user_id,
            action=action,
            before_state=before_state,
            after_state=after_state,
        )
        self.db.add(entry)
        self.db.flush()
        return entry

    def list_logs(
        self,
        document_id: Optional[UUID] = None,
        limit: int = 100,
    ) -> list[tuple[AuditLog, Optional[str]]]:
        stmt = (
            select(AuditLog, User.email)
            .outerjoin(User, User.id == AuditLog.user_id)
            .order_by(AuditLog.timestamp.desc())
            .limit(limit)
        )
        if document_id is not None:
            stmt = stmt.where(AuditLog.document_id == document_id)
        return list(self.db.execute(stmt).all())
