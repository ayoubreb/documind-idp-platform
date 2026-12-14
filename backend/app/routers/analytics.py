"""Routes d'analytique KPIs temps réel et journal d'audit (/api/v1/analytics & /api/v1/audit-logs)."""

from datetime import date, datetime, time, timezone
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import get_current_user
from app.models.entities import Anomaly, DocStatus, Document, User
from app.schemas.api import AuditLogRead, KPIResponse
from app.services.audit import AuditService

router = APIRouter(tags=["analytics"])


@router.get("/analytics/kpis", response_model=KPIResponse)
def get_kpis(
    from_date: Optional[date] = Query(default=None),
    to_date: Optional[date] = Query(default=None),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> KPIResponse:
    stmt = select(Document)
    if from_date is not None:
        start_dt = datetime.combine(from_date, time.min, tzinfo=timezone.utc)
        stmt = stmt.where(Document.created_at >= start_dt)
    if to_date is not None:
        end_dt = datetime.combine(to_date, time.max, tzinfo=timezone.utc)
        stmt = stmt.where(Document.created_at <= end_dt)

    docs = list(db.scalars(stmt).all())
    total = len(docs)
    processed = [d for d in docs if d.status != DocStatus.PENDING]
    n_processed = len(processed)

    stp_count = sum(1 for d in processed if d.status == DocStatus.AUTO_VALIDATED)
    hitl_count = sum(
        1
        for d in processed
        if d.status in {DocStatus.NEEDS_REVIEW, DocStatus.VALIDATED, DocStatus.REJECTED}
    )

    stp_rate = round((stp_count / n_processed) * 100.0, 2) if n_processed else 0.0
    hitl_rate = round((hitl_count / n_processed) * 100.0, 2) if n_processed else 0.0

    latencies = [
        d.processing_time_ms for d in processed if d.processing_time_ms is not None
    ]
    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    doc_ids = {d.id for d in docs}
    anomaly_breakdown: dict[str, int] = {}
    if doc_ids:
        anomalies = list(
            db.scalars(select(Anomaly).where(Anomaly.document_id.in_(doc_ids))).all()
        )
        for anom in anomalies:
            anomaly_breakdown[anom.rule_code] = (
                anomaly_breakdown.get(anom.rule_code, 0) + 1
            )

    doc_type_breakdown: dict[str, int] = {}
    status_breakdown: dict[str, int] = {}
    for d in docs:
        dt_key = d.doc_type.value if d.doc_type else "NON_CLASSE"
        doc_type_breakdown[dt_key] = doc_type_breakdown.get(dt_key, 0) + 1
        status_breakdown[d.status.value] = status_breakdown.get(d.status.value, 0) + 1

    # Précision champs pré/post HITL : % de champs inchangés lors des validations humaines + STP
    total_fields = 0
    unchanged_fields = 0
    for d in processed:
        if not d.extractions:
            continue
        ext = d.extractions[0]
        if d.status == DocStatus.AUTO_VALIDATED:
            n_f = len(ext.extracted_data or {})
            total_fields += n_f
            unchanged_fields += n_f
        elif d.status == DocStatus.VALIDATED and ext.validated_data:
            for k, orig_node in (ext.extracted_data or {}).items():
                total_fields += 1
                orig_val = (
                    orig_node.get("value") if isinstance(orig_node, dict) else orig_node
                )
                val_node = ext.validated_data.get(k)
                new_val = (
                    val_node.get("value") if isinstance(val_node, dict) else val_node
                )
                if str(orig_val or "") == str(new_val or ""):
                    unchanged_fields += 1

    accuracy = (
        round((unchanged_fields / total_fields) * 100.0, 2)
        if total_fields > 0
        else 100.0
    )

    return KPIResponse(
        total_documents=total,
        processed_documents=n_processed,
        stp_count=stp_count,
        hitl_count=hitl_count,
        stp_rate=stp_rate,
        hitl_rate=hitl_rate,
        avg_latency_ms=avg_latency,
        anomaly_breakdown=anomaly_breakdown,
        doc_type_breakdown=doc_type_breakdown,
        status_breakdown=status_breakdown,
        accuracy_pre_post_hitl=accuracy,
    )


@router.get("/audit-logs", response_model=list[AuditLogRead])
def list_audit_logs(
    document_id: Optional[UUID] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[AuditLogRead]:
    rows = AuditService(db).list_logs(document_id=document_id, limit=limit)
    return [
        AuditLogRead(
            id=log.id,
            document_id=log.document_id,
            user_id=log.user_id,
            user_email=email,
            action=log.action,
            before_state=log.before_state,
            after_state=log.after_state,
            timestamp=log.timestamp,
        )
        for log, email in rows
    ]
