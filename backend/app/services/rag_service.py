"""Chantier 4 : Indexation Vectorielle pgvector/SQLite, Dédoublonnage Sémantique R2b & Assistant RAG Auditeur Hybride."""

import re
from decimal import Decimal
from typing import Any, Optional
from uuid import UUID

import httpx
from rapidfuzz import fuzz
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from ai_pipeline.embeddings import (
    ResilientEmbeddingService,
    cosine_similarity_vec,
)
from app.core.config import settings
from app.models.entities import (
    DocStatus,
    DocType,
    Document,
    DocumentChunk,
    Extraction,
    Severity,
)
from app.schemas.api import RAGCitation, RAGQueryRequest, RAGQueryResponse
from app.services.compliance_engine import (
    ComplianceFinding,
    _norm_str,
    _to_date,
    _to_decimal,
    _val,
)

RAG_SYSTEM_PROMPT = """Tu es l'Assistant Auditeur Conformité Procure-to-Pay de DocuMind AI.
Réponds en français de manière concise, factuelle et analytique EXCLUSIVEMENT à partir des sources documentaires fournies.
Règles strictes :
1. Cite systématiquement tes sources entre crochets (ex: [Source 1], [Source 2]).
2. N'invente jamais de montant, d'IBAN, de date ou d'anomalie absent des sources.
3. Si aucune source ne répond à la question, indique-le explicitement."""


def build_embedding_service() -> ResilientEmbeddingService:
    return ResilientEmbeddingService(
        backend=settings.embedding_backend,
        gemini_api_key=settings.gemini_api_key,
        gemini_model=settings.gemini_embedding_model,
        ollama_base_url=settings.ollama_base_url,
        ollama_model=settings.ollama_embedding_model,
        allow_offline_fallback=True,
    )


def _split_ocr_into_passages(raw_ocr_text: str, max_chars: int = 380) -> list[str]:
    """Découpe le texte OCR en passages de lignes intactes pour garantir des citations exactes vérifiables."""
    lines = [
        ln.strip()
        for ln in (raw_ocr_text or "").splitlines()
        if ln.strip() and ln.strip() != "---"
    ]
    if not lines:
        return []

    passages: list[str] = []
    cur_lines: list[str] = []
    cur_len = 0
    for ln in lines:
        if cur_len + len(ln) + 1 > max_chars and cur_lines:
            passages.append(" | ".join(cur_lines))
            # Chevauchement d'une ligne pour préserver le contexte inter-lignes
            cur_lines = [cur_lines[-1], ln]
            cur_len = sum(len(x) for x in cur_lines)
        else:
            cur_lines.append(ln)
            cur_len += len(ln) + 1
    if cur_lines:
        passages.append(" | ".join(cur_lines))
    return passages[:12]


class HybridAuditRAGService:
    """Gère les embeddings pgvector/SQLite, la règle R2b anti-doublon sémantique et les requêtes RAG hybrides."""

    def __init__(
        self,
        db: Session,
        embedder: Optional[ResilientEmbeddingService] = None,
    ) -> None:
        self.db = db
        self.embedder = embedder or build_embedding_service()

    def build_and_store_chunks(
        self,
        doc: Document,
        raw_ocr_text: str,
        extracted_data: dict[str, Any],
    ) -> tuple[list[float], str]:
        """Construit et persiste les chunks vectoriels (DOCUMENT_SUMMARY, LINE_ITEM, OCR_PASSAGE)."""
        for old_c in list(doc.chunks):
            self.db.delete(old_c)
        self.db.flush()

        chunk_specs: list[tuple[str, str]] = []

        # Chunk 0 : résumé canonique du document (utilisé pour le dédoublonnage sémantique R2b)
        summary_txt = (raw_ocr_text or "").strip()[:2500]
        if not summary_txt:
            flat_vals = [
                f"{k}: {v.get('value')}"
                for k, v in (extracted_data or {}).items()
                if k != "line_items"
                and isinstance(v, dict)
                and v.get("value") is not None
            ]
            summary_txt = " | ".join(flat_vals) or doc.filename
        chunk_specs.append(("DOCUMENT_SUMMARY", summary_txt))

        # Chunks lignes d'articles : verbatim source_quote pour citations exactes sur les tableaux
        line_items = (extracted_data or {}).get("line_items")
        if isinstance(line_items, list):
            for item in line_items[:20]:
                if not isinstance(item, dict) or not item.get("description"):
                    continue
                quote = str(
                    item.get("source_quote")
                    or (
                        f"{item.get('description')} | Qté: {item.get('quantity')} | "
                        f"PU HT: {item.get('unit_price_ht')} | Total HT: {item.get('line_total_ht')}"
                    )
                ).strip()
                if quote:
                    chunk_specs.append(("LINE_ITEM", quote))

        # Chunks passages OCR
        for passage in _split_ocr_into_passages(raw_ocr_text):
            chunk_specs.append(("OCR_PASSAGE", passage))

        texts_to_embed = [content for _, content in chunk_specs]
        vectors, model_used = self.embedder.embed_texts(texts_to_embed)

        for idx, ((c_type, c_text), vec) in enumerate(zip(chunk_specs, vectors)):
            self.db.add(
                DocumentChunk(
                    document_id=doc.id,
                    chunk_index=idx,
                    chunk_type=c_type,
                    content=c_text,
                    embedding_model=model_used,
                    embedding=vec,
                )
            )
        self.db.flush()
        return vectors[0], model_used

    def evaluate_r2b_semantic_duplicate(
        self,
        doc_type: DocType | str,
        extracted_data: dict[str, Any],
        doc_summary_vec: list[float],
        embedding_model: str,
        current_document_id: Optional[UUID] = None,
    ) -> Optional[ComplianceFinding]:
        """R2b — SEMANTIC_DUPLICATE (CRITICAL) :
        Ne déclenche QUE si cosine_similarity >= 0.94 ET (montant TTC identique OU numéro proche RapidFuzz >= 88%),
        avec protection explicite des factures mensuelles récurrentes légitimes.
        """
        dtype = doc_type if isinstance(doc_type, DocType) else DocType(str(doc_type))
        if dtype not in {DocType.FACTURE, DocType.BON_COMMANDE} or not doc_summary_vec:
            return None

        ref_key = "invoice_number" if dtype == DocType.FACTURE else "po_number"
        cur_ref = _norm_str(_val(extracted_data, ref_key))
        cur_ttc = _to_decimal(_val(extracted_data, "amount_ttc"))
        cur_iss_date = _to_date(_val(extracted_data, "issue_date"))
        threshold = float(settings.semantic_dup_threshold)

        # Sur PostgreSQL avec pgvector, pré-filtrer par distance cosinus SQL native (<=>)
        pg_sim_by_doc: dict[UUID, float] = {}
        bind = self.db.get_bind()
        if bind is not None and bind.dialect.name == "postgresql":
            vec_literal = (
                "[" + ",".join(f"{float(v):.6f}" for v in doc_summary_vec) + "]"
            )
            sql = text(
                "SELECT dc.document_id, 1 - (dc.embedding <=> CAST(:qvec AS vector)) AS cos_sim "
                "FROM document_chunks dc "
                "JOIN documents d ON d.id = dc.document_id "
                "WHERE dc.chunk_type = 'DOCUMENT_SUMMARY' "
                "  AND dc.embedding_model = :emodel "
                "  AND d.doc_type = :dtype "
                "  AND d.status != 'REJECTED' "
                "ORDER BY dc.embedding <=> CAST(:qvec AS vector) ASC LIMIT 15"
            )
            try:
                for row in self.db.execute(
                    sql,
                    {
                        "qvec": vec_literal,
                        "emodel": embedding_model,
                        "dtype": dtype.value,
                    },
                ).all():
                    pg_sim_by_doc[UUID(str(row[0]))] = float(row[1])
            except Exception:
                pg_sim_by_doc = {}

        stmt = (
            select(Document, Extraction)
            .join(Extraction, Extraction.document_id == Document.id)
            .where(Document.doc_type == dtype)
            .where(Document.status != DocStatus.REJECTED)
        )
        if current_document_id is not None:
            stmt = stmt.where(Document.id != current_document_id)

        for other_doc, other_ext in self.db.execute(stmt).all():
            other_payload = other_ext.validated_data or other_ext.extracted_data or {}
            o_ref = _norm_str(_val(other_payload, ref_key))
            o_ttc = _to_decimal(_val(other_payload, "amount_ttc"))
            o_iss_date = _to_date(_val(other_payload, "issue_date"))

            # Si R2 exact (DUPLICATE_INVOICE : même n° exact + même montant) s'applique déjà, laisser R2 le signaler sans doublonner
            if (
                dtype == DocType.FACTURE
                and cur_ref
                and o_ref
                and cur_ref == o_ref
                and cur_ttc is not None
                and o_ttc is not None
                and abs(cur_ttc - o_ttc) <= Decimal("0.01")
            ):
                continue

            if other_doc.id in pg_sim_by_doc:
                cos_sim = pg_sim_by_doc[other_doc.id]
            else:
                summary_chunk = next(
                    (
                        c
                        for c in other_doc.chunks
                        if c.chunk_type == "DOCUMENT_SUMMARY"
                        and c.embedding_model == embedding_model
                    ),
                    None,
                )
                if summary_chunk is not None and summary_chunk.embedding:
                    other_vec = summary_chunk.embedding
                else:
                    re_vecs, _ = self.embedder.embed_texts(
                        [(other_ext.raw_ocr_text or "")[:2500] or other_doc.filename]
                    )
                    other_vec = re_vecs[0]
                cos_sim = cosine_similarity_vec(doc_summary_vec, other_vec)

            if cos_sim < threshold:
                continue

            same_ttc = (
                cur_ttc is not None
                and o_ttc is not None
                and abs(cur_ttc - o_ttc) <= Decimal("0.02")
            )
            ref_sim = float(fuzz.WRatio(cur_ref, o_ref)) if (cur_ref and o_ref) else 0.0
            close_ref = ref_sim >= 88.0

            if not (same_ttc or close_ref):
                continue

            # Protection anti-faux-positifs : facture mensuelle récurrente légitime (dates espacées >= 25j et numéros distincts)
            is_legit_recurring_monthly = (
                cur_iss_date is not None
                and o_iss_date is not None
                and abs((cur_iss_date - o_iss_date).days) >= 25
                and bool(cur_ref and o_ref and cur_ref != o_ref)
            )
            if is_legit_recurring_monthly:
                continue

            reason_parts: list[str] = [f"cosinus={cos_sim:.3f} >= {threshold:.2f}"]
            if same_ttc and cur_ttc is not None:
                reason_parts.append(f"TTC identique ({cur_ttc:.2f})")
            if close_ref:
                reason_parts.append(
                    f"réf. proche '{cur_ref}'~'{o_ref}' ({ref_sim:.1f}%)"
                )

            return ComplianceFinding(
                rule_code="SEMANTIC_DUPLICATE",
                severity=Severity.CRITICAL,
                description=(
                    f"Doublon sémantique vectoriel détecté ({', '.join(reason_parts)}) "
                    f"avec le document {other_doc.id} ('{other_doc.filename}')."
                ),
            )

        return None

    def _ensure_doc_indexed(self, doc: Document, ext: Extraction) -> None:
        if not doc.chunks:
            payload = ext.validated_data or ext.extracted_data or {}
            self.build_and_store_chunks(doc, ext.raw_ocr_text or "", payload)
            self.db.commit()

    def _generate_llm_answer(
        self, question: str, context_block: str
    ) -> tuple[Optional[str], str]:
        """Tente une synthèse RAG ancrée via Gemini ou Ollama (temperature=0.0), sinon repli déterministe."""
        backend = (settings.llm_backend or "ollama").strip().lower()
        user_msg = f"Question de l'auditeur :\n{question}\n\nSources vérifiées :\n{context_block}"

        if backend == "gemini" and settings.gemini_api_key:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{settings.gemini_model}:generateContent"
            )
            payload = {
                "systemInstruction": {"parts": [{"text": RAG_SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
                "generationConfig": {"temperature": 0.0},
            }
            try:
                with httpx.Client(timeout=20.0) as client:
                    resp = client.post(
                        url, params={"key": settings.gemini_api_key}, json=payload
                    )
                    resp.raise_for_status()
                    ans = resp.json()["candidates"][0]["content"]["parts"][0][
                        "text"
                    ].strip()
                    if ans:
                        return ans, f"gemini:{settings.gemini_model}"
            except Exception:
                pass

        if backend == "ollama":
            try:
                rag_timeout = httpx.Timeout(
                    connect=4.0, read=15.0, write=10.0, pool=4.0
                )
                with httpx.Client(timeout=rag_timeout) as client:
                    resp = client.post(
                        f"{settings.ollama_base_url.rstrip('/')}/api/chat",
                        json={
                            "model": settings.ollama_model,
                            "stream": False,
                            "options": {"temperature": 0.0, "num_ctx": 2048},
                            "messages": [
                                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                                {"role": "user", "content": user_msg},
                            ],
                        },
                    )
                    resp.raise_for_status()
                    ans = str(
                        resp.json().get("message", {}).get("content") or ""
                    ).strip()
                    if ans:
                        return ans, f"ollama:{settings.ollama_model}"
            except Exception:
                pass

        return None, "deterministic-grounded"

    @staticmethod
    def _build_deterministic_answer(
        question: str,
        citations: list[RAGCitation],
        total_matched_docs: int,
    ) -> str:
        if not citations:
            return (
                "Aucun document en base ne correspond simultanément à votre question et aux filtres "
                "structurés sélectionnés."
            )

        total_ttc = Decimal("0.00")
        currencies: set[str] = set()
        lines_out: list[str] = [
            f"**Synthèse d'audit ({len(citations)} source(s) pertinente(s) sur {total_matched_docs} dossier(s) filtré(s))** pour : *« {question} »*\n"
        ]
        for cit in citations:
            if cit.amount_ttc:
                amt = _to_decimal(cit.amount_ttc)
                if amt is not None:
                    total_ttc += amt
            if cit.currency:
                currencies.add(cit.currency)

            anom_txt = (
                f" • Anomalies : `{', '.join(cit.anomalies)}`"
                if cit.anomalies
                else " • Conformité : `RAS`"
            )
            amt_txt = (
                f" • Montant TTC : **{cit.amount_ttc} {cit.currency or ''}**".rstrip()
                if cit.amount_ttc
                else ""
            )
            lines_out.append(
                f"- **[Source {cit.source_index}]** `{cit.filename}` (`{cit.doc_type.value if cit.doc_type else 'N/A'}`, "
                f"statut `{cit.status.value}`, fournisseur **{cit.vendor_name or 'N/A'}**{amt_txt}{anom_txt}) — "
                f"*Extrait vérifié* : « {cit.exact_excerpt[:180]} »"
            )

        if total_ttc > Decimal("0"):
            cur_label = "/".join(sorted(currencies)) if currencies else "MAD/EUR"
            lines_out.append(
                f"\n**Cumul financier TTC des sources citées** : `{total_ttc:.2f} {cur_label}`."
            )
        return "\n".join(lines_out)

    def query(self, req: RAGQueryRequest) -> RAGQueryResponse:
        """Exécute une recherche hybride (Filtres SQL structurés + Similarité vectorielle + Boost lexical) et génère la réponse citée."""
        stmt = select(Document).where(Document.status != DocStatus.PENDING)
        applied_filters: dict[str, Any] = {}

        if req.doc_type is not None:
            stmt = stmt.where(Document.doc_type == req.doc_type)
            applied_filters["doc_type"] = req.doc_type.value
        if req.status is not None:
            stmt = stmt.where(Document.status == req.status)
            applied_filters["status"] = req.status.value

        candidate_docs = list(self.db.scalars(stmt).all())
        filtered_docs: list[tuple[Document, Extraction, dict[str, Any], list[str]]] = []

        v_filter = req.vendor.strip().lower() if req.vendor else None
        rule_filter = req.rule_code.strip().upper() if req.rule_code else None
        if v_filter:
            applied_filters["vendor"] = req.vendor
        if req.has_anomaly is not None:
            applied_filters["has_anomaly"] = req.has_anomaly
        if rule_filter:
            applied_filters["rule_code"] = rule_filter
        if req.min_amount_ttc is not None:
            applied_filters["min_amount_ttc"] = str(req.min_amount_ttc)
        if req.max_amount_ttc is not None:
            applied_filters["max_amount_ttc"] = str(req.max_amount_ttc)

        for doc in candidate_docs:
            if not doc.extractions:
                continue
            ext = doc.extractions[0]
            payload = ext.validated_data or ext.extracted_data or {}
            unresolved_codes = [a.rule_code for a in doc.anomalies if not a.resolved]

            if req.has_anomaly is True and not unresolved_codes:
                continue
            if req.has_anomaly is False and unresolved_codes:
                continue
            if rule_filter and rule_filter not in {
                a.rule_code.upper() for a in doc.anomalies
            }:
                continue

            vendor_str = str(
                _val(payload, "vendor_name") or _val(payload, "account_holder") or ""
            )
            if v_filter and (
                v_filter not in vendor_str.lower()
                and fuzz.partial_ratio(v_filter, vendor_str.lower()) < 82.0
            ):
                continue

            ttc_dec = _to_decimal(_val(payload, "amount_ttc"))
            if req.min_amount_ttc is not None and (
                ttc_dec is None or ttc_dec < req.min_amount_ttc
            ):
                continue
            if req.max_amount_ttc is not None and (
                ttc_dec is None or ttc_dec > req.max_amount_ttc
            ):
                continue

            self._ensure_doc_indexed(doc, ext)
            filtered_docs.append((doc, ext, payload, unresolved_codes))

        query_vec, q_embed_model = self.embedder.embed_query(req.query)
        q_tokens = {
            tok
            for tok in re.findall(r"[a-zA-ZÀ-ÿ0-9]{3,}", req.query.lower())
            if tok
            not in {
                "les",
                "des",
                "une",
                "dans",
                "pour",
                "avec",
                "quel",
                "quels",
                "quelles",
                "sont",
                "est",
            }
        }

        scored_chunks: list[
            tuple[float, Document, dict[str, Any], list[str], DocumentChunk]
        ] = []

        for doc, _ext, payload, anom_codes in filtered_docs:
            best_for_doc: Optional[
                tuple[float, Document, dict[str, Any], list[str], DocumentChunk]
            ] = None
            for chunk in doc.chunks:
                if chunk.embedding_model == q_embed_model and chunk.embedding:
                    c_vec = chunk.embedding
                else:
                    c_vecs, _ = self.embedder.embed_texts([chunk.content])
                    c_vec = c_vecs[0]

                cos_s = max(0.0, cosine_similarity_vec(query_vec, c_vec))
                c_low = chunk.content.lower()
                lex_hits = sum(1 for tok in q_tokens if tok in c_low)
                lex_score = (lex_hits / len(q_tokens)) if q_tokens else 0.0

                # Bonus léger sur les chunks granulaires (LINE_ITEM / OCR_PASSAGE) pour des citations précises
                granularity_bonus = (
                    0.03 if chunk.chunk_type in {"LINE_ITEM", "OCR_PASSAGE"} else 0.0
                )
                hybrid_score = round(
                    min(1.0, 0.70 * cos_s + 0.30 * lex_score + granularity_bonus), 4
                )

                cand_tuple = (hybrid_score, doc, payload, anom_codes, chunk)
                if best_for_doc is None or hybrid_score > best_for_doc[0]:
                    best_for_doc = cand_tuple

            if best_for_doc is not None:
                scored_chunks.append(best_for_doc)

        scored_chunks.sort(key=lambda item: item[0], reverse=True)
        top_selected = scored_chunks[: req.top_k]

        citations: list[RAGCitation] = []
        context_blocks: list[str] = []

        for s_idx, (h_score, doc, payload, anom_codes, chunk) in enumerate(
            top_selected, start=1
        ):
            vendor_val = _val(payload, "vendor_name") or _val(payload, "account_holder")
            ttc_val = _val(payload, "amount_ttc")
            cur_val = _val(payload, "currency")
            rev_url = f"{settings.frontend_base_url}/Validation_HITL?doc_id={doc.id}"

            cit = RAGCitation(
                source_index=s_idx,
                document_id=doc.id,
                filename=doc.filename,
                doc_type=doc.doc_type,
                status=doc.status,
                vendor_name=str(vendor_val) if vendor_val else None,
                amount_ttc=str(ttc_val) if ttc_val is not None else None,
                currency=str(cur_val) if cur_val else None,
                anomalies=anom_codes,
                chunk_type=chunk.chunk_type,
                exact_excerpt=chunk.content,
                similarity_score=h_score,
                review_url=rev_url,
            )
            citations.append(cit)
            context_blocks.append(
                f"[Source {s_idx}] Fichier={doc.filename} | DocumentID={doc.id} | "
                f"Type={doc.doc_type.value if doc.doc_type else 'N/A'} | Statut={doc.status.value} | "
                f"Fournisseur={vendor_val or 'N/A'} | Montant_TTC={ttc_val or 'N/A'} {cur_val or ''} | "
                f"Anomalies={anom_codes or 'Aucune'}\n"
                f"Extrait exact ({chunk.chunk_type}) : {chunk.content}"
            )

        llm_answer: Optional[str] = None
        gen_mode = "deterministic-grounded"
        if citations:
            llm_answer, gen_mode = self._generate_llm_answer(
                req.query, "\n\n".join(context_blocks)
            )

        final_answer = (
            llm_answer
            if llm_answer
            else self._build_deterministic_answer(
                req.query, citations, len(filtered_docs)
            )
        )

        return RAGQueryResponse(
            query=req.query,
            answer=final_answer,
            citations=citations,
            matched_documents_count=len(filtered_docs),
            embedding_model=q_embed_model,
            generation_mode=gen_mode,
            applied_filters=applied_filters,
        )

    def reindex_all_documents(self) -> dict[str, Any]:
        """Ré-indexe tous les documents traités en base dans document_chunks."""
        docs = list(
            self.db.scalars(
                select(Document).where(Document.status != DocStatus.PENDING)
            ).all()
        )
        indexed = 0
        model_used = "none"
        for doc in docs:
            if not doc.extractions:
                continue
            ext = doc.extractions[0]
            payload = ext.validated_data or ext.extracted_data or {}
            _, model_used = self.build_and_store_chunks(
                doc, ext.raw_ocr_text or "", payload
            )
            indexed += 1
        self.db.commit()
        return {"indexed_documents": indexed, "embedding_model": model_used}
