"""Routes REST de gestion du cycle de vie documentaire (/api/v1/documents)."""

import csv
import io
import json
from pathlib import Path
from typing import Any, Literal, Optional
from uuid import UUID

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz
from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ai_pipeline.forensics import render_ela_heatmap_png_bytes
from ai_pipeline.preprocessing import (
    render_annotated_page_png_bytes,
    render_page_png_bytes,
)
from app.core.database import get_db
from app.core.security import get_current_user, require_roles
from app.models.entities import (
    AuditAction,
    DocStatus,
    DocType,
    Document,
    Severity,
    User,
    UserRole,
)
from app.schemas.api import (
    AnomalyItem,
    AuditLogRead,
    DocumentDetailResponse,
    DocumentListResponse,
    DocumentSummary,
    DocumentValidationRequest,
    ExtractionRead,
    ProcessResponse,
    UploadResponse,
    ValidationResponse,
)
from app.services.audit import AuditService
from app.services.ingestion import IngestionService, ValidationService

router = APIRouter(prefix="/documents", tags=["documents"])


def _extract_vendor_from_doc(doc: Document) -> Optional[str]:
    if not doc.extractions:
        return None
    payload = (
        doc.extractions[0].validated_data or doc.extractions[0].extracted_data or {}
    )
    for key in ("vendor_name", "account_holder"):
        node = payload.get(key)
        if isinstance(node, dict) and node.get("value"):
            return str(node["value"])
        if isinstance(node, str) and node:
            return node
    return None


def _to_summary(doc: Document) -> DocumentSummary:
    unresolved = [a for a in doc.anomalies if not a.resolved]
    crit_count = sum(1 for a in unresolved if a.severity == Severity.CRITICAL)
    return DocumentSummary(
        id=doc.id,
        filename=doc.filename,
        file_hash_sha256=doc.file_hash_sha256,
        doc_type=doc.doc_type,
        classif_confidence=doc.classif_confidence,
        global_confidence=doc.global_confidence,
        status=doc.status,
        processing_time_ms=doc.processing_time_ms,
        anomaly_count=len(unresolved),
        critical_anomaly_count=crit_count,
        vendor_name=_extract_vendor_from_doc(doc),
        created_at=doc.created_at,
    )


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
)
def upload_document(
    file: UploadFile = File(...),
    user: User = Depends(
        require_roles([UserRole.ANALYST, UserRole.ADMIN, UserRole.SERVICE_N8N])
    ),
    db: Session = Depends(get_db),
) -> UploadResponse:
    return IngestionService(db).upload_document(file, user)


@router.post(
    "/split-upload",
    status_code=status.HTTP_201_CREATED,
)
def split_and_upload_bundle(
    file: UploadFile = File(...),
    auto_process: bool = Query(default=True),
    ocr: Optional[Literal["paddle", "tesseract"]] = Query(default=None),
    llm: Optional[Literal["gemini", "ollama", "regex"]] = Query(default=None),
    vlm: Optional[bool] = Query(default=None),
    user: User = Depends(
        require_roles([UserRole.ANALYST, UserRole.ADMIN, UserRole.SERVICE_N8N])
    ),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Découpe automatiquement une liasse PDF multi-documents page par page et ingère chaque sous-document."""
    return IngestionService(db).split_and_ingest_bundle(
        upload=file,
        current_user=user,
        auto_process=auto_process,
        ocr_choice=ocr,
        llm_choice=llm,
        vlm_enabled=vlm,
    )


@router.post("/{doc_id}/process", response_model=ProcessResponse)
def process_document(
    doc_id: UUID,
    ocr: Optional[Literal["paddle", "tesseract"]] = Query(default=None),
    llm: Optional[Literal["gemini", "ollama", "regex"]] = Query(default=None),
    vlm: Optional[bool] = Query(
        default=None,
        description="Activer l'envoi multimodal des images de pages au VLM (Gemini Vision / Ollama VLM)",
    ),
    user: User = Depends(
        require_roles([UserRole.ANALYST, UserRole.ADMIN, UserRole.SERVICE_N8N])
    ),
    db: Session = Depends(get_db),
) -> ProcessResponse:
    return IngestionService(db).process_document(
        document_id=doc_id,
        current_user=user,
        ocr_choice=ocr,
        llm_choice=llm,
        vlm_enabled=vlm,
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(
    status_filter: Optional[DocStatus] = Query(default=None, alias="status"),
    doc_type: Optional[DocType] = Query(default=None),
    has_anomaly: Optional[bool] = Query(default=None),
    vendor: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=25, ge=1, le=200),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentListResponse:
    stmt = select(Document).order_by(Document.created_at.desc())
    if status_filter is not None:
        stmt = stmt.where(Document.status == status_filter)
    if doc_type is not None:
        stmt = stmt.where(Document.doc_type == doc_type)

    requires_python_filter = has_anomaly is not None or vendor is not None
    if not requires_python_filter:
        from sqlalchemy import func

        count_stmt = select(func.count()).select_from(stmt.subquery())
        total = int(db.scalar(count_stmt) or 0)
        docs = list(db.scalars(stmt.offset((page - 1) * limit).limit(limit)).all())
        summaries = [_to_summary(d) for d in docs]
        return DocumentListResponse(
            total=total, page=page, limit=limit, items=summaries
        )

    docs = list(db.scalars(stmt).all())
    summaries = [_to_summary(d) for d in docs]

    if has_anomaly is True:
        summaries = [s for s in summaries if s.anomaly_count > 0]
    elif has_anomaly is False:
        summaries = [s for s in summaries if s.anomaly_count == 0]

    if vendor:
        v_low = vendor.strip().lower()
        summaries = [
            s
            for s in summaries
            if (s.vendor_name and v_low in s.vendor_name.lower())
            or v_low in s.filename.lower()
        ]

    total = len(summaries)
    start = (page - 1) * limit
    paged = summaries[start : start + limit]
    return DocumentListResponse(total=total, page=page, limit=limit, items=paged)


@router.get("/export")
def export_documents(
    export_format: Literal["csv", "json"] = Query(default="csv", alias="format"),
    status_filter: Optional[DocStatus] = Query(default=None, alias="status"),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    stmt = select(Document).order_by(Document.created_at.desc())
    if status_filter is not None:
        stmt = stmt.where(Document.status == status_filter)

    docs = list(db.scalars(stmt).all())
    rows: list[dict[str, Any]] = []
    for doc in docs:
        latest_ext = doc.extractions[0] if doc.extractions else None
        payload = (
            (latest_ext.validated_data or latest_ext.extracted_data)
            if latest_ext is not None
            else {}
        )
        flat_fields = {
            k: (v.get("value") if isinstance(v, dict) else v)
            for k, v in payload.items()
        }
        rows.append(
            {
                "document_id": str(doc.id),
                "filename": doc.filename,
                "sha256": doc.file_hash_sha256,
                "doc_type": doc.doc_type.value if doc.doc_type else None,
                "status": doc.status.value,
                "global_confidence": doc.global_confidence,
                "processing_time_ms": doc.processing_time_ms,
                "created_at": doc.created_at.isoformat(),
                "fields": flat_fields,
            }
        )

    if export_format == "json":
        content = json.dumps(rows, ensure_ascii=False, indent=2)
        return StreamingResponse(
            io.BytesIO(content.encode("utf-8")),
            media_type="application/json",
            headers={
                "Content-Disposition": 'attachment; filename="documind_export.json"'
            },
        )

    csv_buf = io.StringIO()
    fieldnames = [
        "document_id",
        "filename",
        "doc_type",
        "status",
        "global_confidence",
        "processing_time_ms",
        "vendor_name",
        "invoice_or_ref",
        "amount_ttc",
        "currency",
        "created_at",
    ]
    writer = csv.DictWriter(csv_buf, fieldnames=fieldnames)
    writer.writeheader()
    for r in rows:
        f = r["fields"]
        writer.writerow(
            {
                "document_id": r["document_id"],
                "filename": r["filename"],
                "doc_type": r["doc_type"],
                "status": r["status"],
                "global_confidence": r["global_confidence"],
                "processing_time_ms": r["processing_time_ms"],
                "vendor_name": f.get("vendor_name") or f.get("account_holder") or "",
                "invoice_or_ref": (
                    f.get("invoice_number")
                    or f.get("po_number")
                    or f.get("certificate_number")
                    or f.get("iban")
                    or ""
                ),
                "amount_ttc": f.get("amount_ttc") or "",
                "currency": f.get("currency") or "",
                "created_at": r["created_at"],
            }
        )

    return StreamingResponse(
        io.BytesIO(csv_buf.getvalue().encode("utf-8")),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="documind_export.csv"'},
    )


@router.get("/{doc_id}", response_model=DocumentDetailResponse)
def get_document_detail(
    doc_id: UUID,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DocumentDetailResponse:
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {doc_id} introuvable.",
        )

    latest_ext = doc.extractions[0] if doc.extractions else None
    audit_rows = AuditService(db).list_logs(document_id=doc.id)

    return DocumentDetailResponse(
        document=_to_summary(doc),
        extraction=(
            ExtractionRead.model_validate(latest_ext)
            if latest_ext is not None
            else None
        ),
        anomalies=[AnomalyItem.model_validate(a) for a in doc.anomalies],
        preview_url=f"/api/v1/documents/{doc.id}/preview",
        audit_history=[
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
            for log, email in audit_rows
        ],
    )


@router.get("/{doc_id}/pages")
def get_document_page_count(
    doc_id: UUID,
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, int]:
    doc = db.get(Document, doc_id)
    if doc is None or not Path(doc.file_path).exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Fichier introuvable."
        )
    path = Path(doc.file_path)
    if path.suffix.lower() == ".pdf":
        with fitz.open(path) as pdf:
            return {"page_count": len(pdf)}
    return {"page_count": 1}


@router.get("/{doc_id}/preview")
def preview_document_page(
    doc_id: UUID,
    page: int = Query(default=0, ge=0),
    annotated: bool = Query(
        default=False,
        description="Superposer les Bounding Boxes IA colorées par niveau de confiance",
    ),
    highlight_field: Optional[str] = Query(
        default=None,
        description="Nom du champ extrait à cibler visuellement sur l'aperçu",
    ),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    doc = db.get(Document, doc_id)
    if doc is None or not Path(doc.file_path).exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Fichier introuvable."
        )

    if annotated and doc.extractions:
        latest_ext = doc.extractions[0]
        payload = latest_ext.validated_data or latest_ext.extracted_data or {}
        png_bytes = render_annotated_page_png_bytes(
            doc.file_path,
            extracted_data=payload,
            page_index=page,
            dpi=180,
            highlight_field=highlight_field,
        )
    else:
        png_bytes = render_page_png_bytes(doc.file_path, page_index=page, dpi=180)
    return Response(content=png_bytes, media_type="image/png")


@router.get("/{doc_id}/forensics/ela")
def preview_document_ela_heatmap(
    doc_id: UUID,
    page: int = Query(default=0, ge=0),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    """Génère la carte thermique forensique Error Level Analysis (ELA) superposée au document."""
    doc = db.get(Document, doc_id)
    if doc is None or not Path(doc.file_path).exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Fichier introuvable."
        )
    png_bytes = render_ela_heatmap_png_bytes(doc.file_path, page_index=page, dpi=180)
    return Response(content=png_bytes, media_type="image/png")


@router.patch("/{doc_id}/validate", response_model=ValidationResponse)
def validate_document(
    doc_id: UUID,
    payload: DocumentValidationRequest,
    user: User = Depends(require_roles([UserRole.ANALYST, UserRole.ADMIN])),
    db: Session = Depends(get_db),
) -> ValidationResponse:
    """Validation humaine HITL (interdite au rôle AUDITOR -> HTTP 403)."""
    return ValidationService(db).apply_hitl_decision(doc_id, payload, user)


@router.patch("/{doc_id}/auto-validate")
def auto_validate_document(
    doc_id: UUID,
    user: User = Depends(require_roles([UserRole.SERVICE_N8N, UserRole.ADMIN])),
    db: Session = Depends(get_db),
) -> dict[str, str]:
    """Confirmation STP dédiée à l'orchestrateur n8n."""
    doc = db.get(Document, doc_id)
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document introuvable."
        )

    has_crit = any(
        a.severity == Severity.CRITICAL and not a.resolved for a in doc.anomalies
    )
    if has_crit:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Impossible d'auto-valider un document présentant une anomalie CRITICAL.",
        )

    if doc.status != DocStatus.AUTO_VALIDATED:
        prev = doc.status.value
        doc.status = DocStatus.AUTO_VALIDATED
        AuditService(db).log_decision(
            document_id=doc.id,
            user_id=user.id,
            action=AuditAction.AUTO_VALIDATE,
            before_state={"status": prev},
            after_state={"status": DocStatus.AUTO_VALIDATED.value},
        )
        db.commit()

    return {"document_id": str(doc.id), "status": doc.status.value}
