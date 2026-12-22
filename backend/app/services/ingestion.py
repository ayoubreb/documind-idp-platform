"""Services métier d'ingestion idempotente SHA-256, d'orchestration IA et de validation HITL."""

import hashlib
import time
import uuid
from pathlib import Path
from typing import Any, Optional
from uuid import UUID

from fastapi import HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ai_pipeline import (
    StructuredExtractor,
    analyze_document_forensics,
    encode_images_to_png_bytes,
    get_default_classifier,
    get_ocr_engine,
    preprocess_document,
    split_pdf_bundle,
)
from app.core.config import settings
from app.models.entities import (
    Anomaly,
    AuditAction,
    DocStatus,
    DocType,
    Document,
    Extraction,
    Severity,
    User,
)
from app.schemas.api import (
    AnomalyItem,
    DocumentValidationRequest,
    ProcessResponse,
    UploadResponse,
    ValidationResponse,
)
from app.services.active_learning import (
    ActiveLearningService,
    extract_field_completeness_and_min_conf,
    get_meta_calibrator,
)
from app.services.anomaly_ml import FraudMLDetector, StatisticalAnomalyDetector
from app.services.audit import AuditService
from app.services.compliance_engine import (
    ComplianceEngine,
    ComplianceFinding,
    compute_global_confidence,
    compute_rules_score,
)
from app.services.rag_service import HybridAuditRAGService
from app.services.supplier_360 import Supplier360Service

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg"}
ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/jpg",
    "application/octet-stream",
}


class IngestionService:
    """Gère l'upload multipart sécurisé (ENF-05) et l'exécution complète du pipeline IA."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def upload_document(self, upload: UploadFile, current_user: User) -> UploadResponse:
        filename = Path(upload.filename or "document.pdf").name
        suffix = Path(filename).suffix.lower()
        content_type = (upload.content_type or "").lower()

        if suffix not in ALLOWED_EXTENSIONS or (
            content_type and content_type not in ALLOWED_CONTENT_TYPES
        ):
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Format non supporté. Seuls les fichiers PDF, PNG et JPG sont autorisés.",
            )

        max_bytes = settings.max_upload_mb * 1024 * 1024
        hasher = hashlib.sha256()
        chunks: list[bytes] = []
        total_bytes = 0

        while True:
            chunk = upload.file.read(65536)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"Taille supérieure à la limite autorisée ({settings.max_upload_mb} Mo).",
                )
            hasher.update(chunk)
            chunks.append(chunk)

        if total_bytes == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Le fichier soumis est vide.",
            )

        sha256_hex = hasher.hexdigest()
        existing = self.db.scalar(
            select(Document).where(Document.file_hash_sha256 == sha256_hex)
        )
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Doublon binaire SHA-256 détecté : ce fichier correspond déjà au document {existing.id}."
                ),
            )

        storage_dir = Path(settings.upload_dir)
        storage_dir.mkdir(parents=True, exist_ok=True)
        doc_id = uuid.uuid4()
        stored_path = storage_dir / f"{doc_id}{suffix}"
        stored_path.write_bytes(b"".join(chunks))

        doc = Document(
            id=doc_id,
            uploaded_by=current_user.id,
            filename=filename,
            file_path=str(stored_path),
            file_hash_sha256=sha256_hex,
            status=DocStatus.PENDING,
        )
        self.db.add(doc)
        self.db.commit()
        self.db.refresh(doc)

        return UploadResponse(
            document_id=doc.id,
            filename=doc.filename,
            sha256=doc.file_hash_sha256,
            status=doc.status,
        )

    def process_document(
        self,
        document_id: UUID,
        current_user: User,
        ocr_choice: Optional[str] = None,
        llm_choice: Optional[str] = None,
        vlm_enabled: Optional[bool] = None,
    ) -> ProcessResponse:
        doc = self.db.get(Document, document_id)
        if doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document {document_id} introuvable.",
            )

        t0 = time.perf_counter()
        doc.status = DocStatus.PROCESSING
        self.db.flush()

        ocr_name = (ocr_choice or settings.ocr_engine).strip().lower()
        llm_name = (llm_choice or settings.llm_backend).strip().lower()
        use_vlm = settings.vlm_enabled if vlm_enabled is None else vlm_enabled

        # 1. Rastérisation 300 DPI + OpenCV (deskew, denoise, CLAHE)
        processed_images = preprocess_document(
            doc.file_path, dpi=300, enable_opencv=True
        )
        vlm_page_pngs = (
            encode_images_to_png_bytes(processed_images, max_pages=4, max_dim=1600)
            if use_vlm and llm_name in {"gemini", "ollama"}
            else None
        )

        # 2. Extraction OCR duale spatialisée (avec norm_bbox par page)
        ocr_engine = get_ocr_engine(ocr_name)
        ocr_result = ocr_engine.extract(processed_images, file_path=doc.file_path)

        # 3. Classification Hybride (Mots + Sous-mots char_wb + Calibration Platt, versionnée)
        classifier = get_default_classifier(settings.model_dir)
        classif_res = classifier.predict(ocr_result.full_text)
        doc_type_enum = DocType(classif_res.doc_type)

        # 3b. Active Learning : récupération des exemples Few-Shot HITL du même fournisseur / classe
        al_service = ActiveLearningService(self.db)
        fs_ctx = al_service.retrieve_few_shot_context(
            doc_type=doc_type_enum.value,
            ocr_text=ocr_result.full_text,
        )

        # 4. Extraction structurée multimodale (Vision + OCR + Few-Shot dynamique + Tableaux)
        extractor = StructuredExtractor(
            backend=llm_name,
            gemini_api_key=settings.gemini_api_key,
            gemini_model=settings.gemini_model,
            ollama_base_url=settings.ollama_base_url,
            ollama_model=settings.ollama_model,
            ollama_vlm_model=settings.ollama_vlm_model,
            ollama_timeout=settings.ollama_timeout_seconds,
            vlm_enabled=use_vlm,
            allow_regex_fallback=True,
        )
        extraction_out = extractor.extract(
            doc_type=doc_type_enum.value,
            ocr_text=ocr_result.full_text,
            ocr_blocks=ocr_result.blocks,
            mean_ocr_conf=ocr_result.mean_confidence,
            images_png=vlm_page_pngs,
            few_shot_prompt=fs_ctx.format_prompt_block(),
        )
        extraction_out.data, applied_hints = al_service.apply_vendor_memory_hints(
            extraction_out.data, fs_ctx
        )

        # 5. Moteur de règles déterministes R1–R5 + Forensique R9 + Dossier 360° (R7–R8) + ML Anti-Fraude & SHAP
        compliance_report = ComplianceEngine(self.db).evaluate(
            doc_type=doc_type_enum,
            extracted_data=extraction_out.data,
            current_document_id=doc.id,
        )
        all_findings: list[ComplianceFinding] = list(compliance_report.findings)

        # 5b. Forensique documentaire (ELA OpenCV + structure/polices PDF)
        forensic_report = analyze_document_forensics(doc.file_path)
        if forensic_report.is_suspicious:
            f_sev = (
                Severity.CRITICAL
                if forensic_report.tamper_score >= 0.75
                else Severity.MEDIUM
            )
            f_reasons = (
                " ".join(forensic_report.metadata_flags[:2])
                if forensic_report.metadata_flags
                else f"Score d'altération forensique = {forensic_report.tamper_score:.2f}."
            )
            all_findings.append(
                ComplianceFinding(
                    rule_code="FORENSIC_TAMPERING_SUSPECTED",
                    severity=f_sev,
                    description=f"Suspicion de falsification documentaire (score={forensic_report.tamper_score:.2f}) : {f_reasons}",
                )
            )

        # 5c. Contrôles croisés Dossier Fournisseur 360° (RIB/BEC, Attestation, Cumul PO)
        cross_signals = Supplier360Service(self.db).evaluate_invoice_360(
            doc_type=doc_type_enum,
            extracted_data=extraction_out.data,
            current_document_id=doc.id,
        )
        all_findings.extend(cross_signals.findings)

        # 5c-bis. Indexation vectorielle pgvector/SQLite & Dédoublonnage sémantique R2b (SEMANTIC_DUPLICATE)
        rag_service = HybridAuditRAGService(self.db)
        doc_summary_vec, emb_model_used = rag_service.build_and_store_chunks(
            doc=doc,
            raw_ocr_text=ocr_result.full_text,
            extracted_data=extraction_out.data,
        )
        r2b_finding = rag_service.evaluate_r2b_semantic_duplicate(
            doc_type=doc_type_enum,
            extracted_data=extraction_out.data,
            doc_summary_vec=doc_summary_vec,
            embedding_model=emb_model_used,
            current_document_id=doc.id,
        )
        if r2b_finding is not None:
            all_findings.append(r2b_finding)

        # 5d. Détecteur statistique historique R6 + Scoring de Fraude ML Hybride Multi-Features avec SHAP exact
        r6_finding = StatisticalAnomalyDetector(self.db).evaluate(
            doc_type=doc_type_enum,
            extracted_data=extraction_out.data,
            current_document_id=doc.id,
        )
        if r6_finding is not None:
            all_findings.append(r6_finding)

        fraud_analysis, ml_fraud_finding = FraudMLDetector(
            self.db
        ).evaluate_and_explain(
            doc_type=doc_type_enum,
            extracted_data=extraction_out.data,
            s_ocr=ocr_result.mean_confidence,
            s_llm=extraction_out.llm_confidence,
            forensic_report=forensic_report.to_dict(),
            iban_novelty_flag=cross_signals.iban_novelty_flag,
            po_cumulative_overrun_pct=cross_signals.po_cumulative_overrun_pct,
            invoice_count_last_7d=cross_signals.invoice_count_last_7d,
            vendor_median_ttc=cross_signals.vendor_median_ttc,
            supplier_key=cross_signals.supplier_key,
        )
        if ml_fraud_finding is not None:
            all_findings.append(ml_fraud_finding)

        s_rules, _ = compute_rules_score(all_findings)
        has_critical = any(f.severity == Severity.CRITICAL for f in all_findings)
        s_global = compute_global_confidence(
            s_ocr=ocr_result.mean_confidence,
            s_classif=classif_res.confidence,
            s_llm=extraction_out.llm_confidence,
            s_rules=s_rules,
            has_critical=has_critical,
        )

        # 5e. Méta-Calibration Conformal Prediction STP & traçabilité Active Learning
        comp_ratio, min_f_conf = extract_field_completeness_and_min_conf(
            extraction_out.data
        )
        conformal_info = get_meta_calibrator(settings.model_dir).predict_conformal(
            [
                ocr_result.mean_confidence,
                classif_res.confidence,
                extraction_out.llm_confidence,
                s_rules,
                comp_ratio,
                min_f_conf,
                max(0.0, 1.0 - float(fraud_analysis.get("fraud_risk_score", 0.0))),
            ]
        )
        fraud_analysis["active_learning"] = {
            "classifier_version": classif_res.model_version,
            "few_shot_examples_used": len(fs_ctx.examples),
            "matched_vendor_memory": fs_ctx.matched_vendor_name,
            "applied_memory_hints": applied_hints,
            "conformal_stp": conformal_info,
        }

        elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))

        # Nettoyage d'un éventuel retraitement précédent
        for old_anom in list(doc.anomalies):
            self.db.delete(old_anom)
        for old_ext in list(doc.extractions):
            self.db.delete(old_ext)
        self.db.flush()

        is_stp = (
            doc_type_enum != DocType.AUTRE
            and not has_critical
            and s_global >= settings.stp_threshold
        )
        new_status = DocStatus.AUTO_VALIDATED if is_stp else DocStatus.NEEDS_REVIEW

        doc.doc_type = doc_type_enum
        doc.classif_confidence = classif_res.confidence
        doc.global_confidence = s_global
        doc.matched_po_id = compliance_report.matched_po_id
        doc.processing_time_ms = elapsed_ms
        doc.status = new_status

        ext_entity = Extraction(
            document_id=doc.id,
            raw_ocr_text=ocr_result.full_text,
            ocr_engine=ocr_result.engine_name,
            extracted_data=extraction_out.data,
            validated_data=extraction_out.data if is_stp else None,
            fraud_analysis=fraud_analysis,
            model_version=extraction_out.model_version,
        )
        self.db.add(ext_entity)

        persisted_anomalies: list[Anomaly] = []
        for finding in all_findings:
            anom = Anomaly(
                document_id=doc.id,
                rule_code=finding.rule_code,
                severity=finding.severity,
                description=finding.description,
                resolved=False,
            )
            self.db.add(anom)
            persisted_anomalies.append(anom)

        self.db.flush()

        if is_stp:
            AuditService(self.db).log_decision(
                document_id=doc.id,
                user_id=current_user.id,
                action=AuditAction.AUTO_VALIDATE,
                before_state={"status": DocStatus.PENDING.value},
                after_state={
                    "status": DocStatus.AUTO_VALIDATED.value,
                    "global_confidence": s_global,
                    "validated_data": extraction_out.data,
                },
            )

        self.db.commit()

        review_url = f"{settings.frontend_base_url}/Validation_HITL?doc_id={doc.id}"
        return ProcessResponse(
            document_id=doc.id,
            doc_type=doc_type_enum,
            classification_confidence=classif_res.confidence,
            global_confidence=s_global,
            status=new_status,
            processing_time_ms=elapsed_ms,
            extracted_data=extraction_out.data,
            anomalies=[
                AnomalyItem(
                    id=a.id,
                    rule_code=a.rule_code,
                    severity=a.severity,
                    description=a.description,
                    resolved=a.resolved,
                )
                for a in persisted_anomalies
            ],
            review_url=review_url,
            fraud_analysis=fraud_analysis,
        )

    def split_and_ingest_bundle(
        self,
        upload: UploadFile,
        current_user: User,
        auto_process: bool = True,
        ocr_choice: Optional[str] = None,
        llm_choice: Optional[str] = None,
        vlm_enabled: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Découpe une liasse PDF multi-documents page par page et ingère chaque sous-document."""
        filename = Path(upload.filename or "bundle.pdf").name
        if Path(filename).suffix.lower() != ".pdf":
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Le découpage multi-documents (Document Splitting) accepte uniquement les fichiers PDF.",
            )

        raw_bytes = upload.file.read(settings.max_upload_mb * 1024 * 1024 + 1)
        if not raw_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Le fichier PDF soumis est vide.",
            )
        if len(raw_bytes) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Taille supérieure à la limite autorisée ({settings.max_upload_mb} Mo).",
            )

        storage_dir = Path(settings.upload_dir)
        bundle_tmp_dir = storage_dir / f"_bundle_{uuid.uuid4().hex[:10]}"
        bundle_tmp_dir.mkdir(parents=True, exist_ok=True)
        bundle_pdf = bundle_tmp_dir / filename
        bundle_pdf.write_bytes(raw_bytes)

        ingested_segments: list[dict[str, Any]] = []
        try:
            clf = get_default_classifier(settings.model_dir)
            ocr_eng = get_ocr_engine(ocr_choice or settings.ocr_engine)
            segments = split_pdf_bundle(
                pdf_path=bundle_pdf,
                output_dir=bundle_tmp_dir,
                classifier=clf,
                ocr_engine=ocr_eng,
            )

            for seg in segments:
                seg_bytes = Path(seg.output_path).read_bytes()
                sha256_hex = hashlib.sha256(seg_bytes).hexdigest()
                existing = self.db.scalar(
                    select(Document).where(Document.file_hash_sha256 == sha256_hex)
                )
                if existing is not None:
                    ingested_segments.append(
                        {
                            **seg.to_dict(),
                            "document_id": str(existing.id),
                            "status": existing.status.value,
                            "duplicate_reused": True,
                        }
                    )
                    continue

                doc_id = uuid.uuid4()
                final_path = storage_dir / f"{doc_id}.pdf"
                final_path.write_bytes(seg_bytes)
                sub_doc = Document(
                    id=doc_id,
                    uploaded_by=current_user.id,
                    filename=seg.output_filename,
                    file_path=str(final_path),
                    file_hash_sha256=sha256_hex,
                    status=DocStatus.PENDING,
                )
                self.db.add(sub_doc)
                self.db.commit()
                self.db.refresh(sub_doc)

                seg_status = sub_doc.status.value
                global_conf: Optional[float] = None
                anom_cnt = 0
                if auto_process:
                    proc_res = self.process_document(
                        document_id=sub_doc.id,
                        current_user=current_user,
                        ocr_choice=ocr_choice,
                        llm_choice=llm_choice,
                        vlm_enabled=vlm_enabled,
                    )
                    seg_status = proc_res.status.value
                    global_conf = proc_res.global_confidence
                    anom_cnt = len(proc_res.anomalies)

                seg_dict = seg.to_dict()
                seg_dict["output_path"] = str(final_path)
                ingested_segments.append(
                    {
                        **seg_dict,
                        "document_id": str(sub_doc.id),
                        "status": seg_status,
                        "global_confidence": global_conf,
                        "anomaly_count": anom_cnt,
                        "duplicate_reused": False,
                    }
                )
        finally:
            # Nettoyage garanti, y compris en cas d'échec OCR/découpage.
            for tmp_f in bundle_tmp_dir.glob("*"):
                try:
                    tmp_f.unlink()
                except OSError:
                    pass
            try:
                bundle_tmp_dir.rmdir()
            except OSError:
                pass

        return {
            "bundle_filename": filename,
            "total_segments": len(ingested_segments),
            "segments": ingested_segments,
        }


class ValidationService:
    """Applique de façon atomique les décisions HITL avec traçabilité immuable (ENF-04)."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def apply_hitl_decision(
        self,
        document_id: UUID,
        payload: DocumentValidationRequest,
        current_user: User,
    ) -> ValidationResponse:
        doc = self.db.get(Document, document_id)
        if doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document {document_id} introuvable.",
            )

        latest_ext: Optional[Extraction] = (
            doc.extractions[0] if doc.extractions else None
        )
        previous_data: dict[str, Any] = (
            (latest_ext.validated_data or latest_ext.extracted_data)
            if latest_ext is not None
            else {}
        )

        before_snapshot = {
            "status": doc.status.value,
            "doc_type": doc.doc_type.value if doc.doc_type else None,
            "data": previous_data,
            "unresolved_anomalies": [
                {"id": str(a.id), "rule_code": a.rule_code, "resolved": a.resolved}
                for a in doc.anomalies
                if not a.resolved
            ],
        }

        doc_type_changed = False
        if (
            payload.corrected_doc_type is not None
            and payload.corrected_doc_type != doc.doc_type
        ):
            doc.doc_type = payload.corrected_doc_type
            doc.classif_confidence = 1.0
            doc_type_changed = True

        resolved_ids = set(payload.resolved_anomaly_ids)
        for anom in doc.anomalies:
            if anom.id in resolved_ids:
                anom.resolved = True

        if latest_ext is not None:
            latest_ext.validated_data = payload.validated_data

        new_status = (
            DocStatus.VALIDATED
            if payload.decision == "VALIDATED"
            else DocStatus.REJECTED
        )
        doc.status = new_status

        if payload.decision == "REJECTED":
            action = AuditAction.REJECT
        elif payload.validated_data != previous_data or doc_type_changed:
            action = AuditAction.MANUAL_EDIT
        else:
            action = AuditAction.APPROVE

        after_snapshot = {
            "status": new_status.value,
            "doc_type": doc.doc_type.value if doc.doc_type else None,
            "data": payload.validated_data,
            "resolved_anomaly_ids": [str(uid) for uid in payload.resolved_anomaly_ids],
        }

        audit_entry = AuditService(self.db).log_decision(
            document_id=doc.id,
            user_id=current_user.id,
            action=action,
            before_state=before_snapshot,
            after_state=after_snapshot,
        )
        self.db.commit()

        # Déclenchement automatique de la boucle Active Learning si le palier de validations HITL est atteint
        if new_status == DocStatus.VALIDATED:
            try:
                ActiveLearningService(self.db).maybe_auto_retrain()
            except Exception:
                pass

        return ValidationResponse(
            document_id=doc.id,
            status=new_status,
            audit_log_id=audit_entry.id,
        )
