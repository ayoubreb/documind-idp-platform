"""Page 6 Streamlit : Assistant Chat RAG Auditeur Hybride (Filtres SQL + Recherche Sémantique pgvector & Citations)."""

from typing import Any, Optional

import httpx
import streamlit as st
from api_client import require_authenticated_client

st.set_page_config(
    page_title="Assistant RAG Auditeur — DocuMind AI", page_icon="💬", layout="wide"
)
client = require_authenticated_client()
role = st.session_state.get("user_role", "AUDITOR")

st.title("💬 Assistant Chat RAG Auditeur — Recherche Hybride & Citations Vérifiées")
st.caption(
    "Combine le filtrage structuré PostgreSQL (fournisseur, statut, anomalies, montants) et la recherche sémantique "
    "vectorielle 256d sur les textes OCR et lignes d'articles, avec preuves exactes et ouverture directe en HITL."
)

if "rag_chat_history" not in st.session_state:
    st.session_state["rag_chat_history"] = []

with st.expander(
    "🎛️ Filtres Structurés PostgreSQL (pré-filtrage exact combiné à la recherche vectorielle)",
    expanded=True,
):
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        vendor_f = st.text_input("Fournisseur", placeholder="Ex: ATLAS LOGISTIQUE")
    with f2:
        dtype_f = st.selectbox(
            "Classe documentaire",
            ["TOUTES", "FACTURE", "BON_COMMANDE", "RIB", "ATTESTATION"],
        )
    with f3:
        status_f = st.selectbox(
            "Statut du dossier",
            ["TOUS", "NEEDS_REVIEW", "AUTO_VALIDATED", "VALIDATED", "REJECTED"],
        )
    with f4:
        anom_f = st.selectbox(
            "Filtre anomalies",
            ["TOUS", "Avec anomalies ouvertes", "Sans anomalie"],
        )

    f5, f6, f7, f8 = st.columns(4)
    with f5:
        rule_f = st.selectbox(
            "Règle R1–R9 spécifique",
            [
                "TOUTES",
                "TVA_MISMATCH",
                "LINE_ITEMS_MISMATCH",
                "DUPLICATE_INVOICE",
                "SEMANTIC_DUPLICATE",
                "INVALID_IBAN",
                "PO_AMOUNT_DIFF",
                "PO_CUMULATIVE_OVERRUN",
                "REGULATORY_EXPIRED",
                "STAT_OUTLIER_AMOUNT",
                "IBAN_RIB_MISMATCH",
                "SUPPLIER_ATTESTATION_EXPIRED",
                "FORENSIC_TAMPERING_SUSPECTED",
                "ML_FRAUD_RISK_HIGH",
            ],
        )
    with f6:
        min_ttc_f = st.number_input(
            "Montant TTC min", min_value=0.0, value=0.0, step=500.0
        )
    with f7:
        max_ttc_f = st.number_input(
            "Montant TTC max (0 = illimité)", min_value=0.0, value=0.0, step=1000.0
        )
    with f8:
        top_k_f = int(
            st.slider("Sources citées (Top-K)", min_value=1, max_value=10, value=5)
        )

    b_col1, b_col2 = st.columns([1, 1])
    with b_col1:
        if st.button(
            "🗑️ Effacer l'historique de conversation", use_container_width=True
        ):
            st.session_state["rag_chat_history"] = []
            st.rerun()
    with b_col2:
        if role in {"ANALYST", "ADMIN"} and st.button(
            "🔄 Ré-indexer les vecteurs documentaires", use_container_width=True
        ):
            try:
                res_idx = client.reindex_rag()
                st.success(
                    f"{res_idx['indexed_documents']} document(s) indexé(s) avec `{res_idx['embedding_model']}`."
                )
            except httpx.HTTPError as exc:
                st.error(f"Erreur de ré-indexation : {exc}")

# Suggestions d'audit en 1 clic
st.markdown("**💡 Questions d'audit rapides :**")
q_col1, q_col2, q_col3 = st.columns(3)
preset_prompt: Optional[str] = None
with q_col1:
    if st.button(
        "🚨 Dossiers avec anomalies ou écarts TVA/PO", use_container_width=True
    ):
        preset_prompt = "Quels documents présentent des anomalies de TVA, de doublon ou d'écart avec le bon de commande ?"
with q_col2:
    if st.button(
        "🚚 Prestations logistiques & transport routier", use_container_width=True
    ):
        preset_prompt = "Recherche les factures et lignes d'articles concernant le transport routier et la logistique."
with q_col3:
    if st.button(
        "🏦 Vérification des RIB, IBAN et attestations", use_container_width=True
    ):
        preset_prompt = "Synthétise les coordonnées bancaires IBAN et la validité des attestations fiscales en base."

user_question = st.chat_input(
    "Posez votre question d'audit (ex: Quelles factures d'ATLAS dépassent 10 000 MAD ?)"
)
active_query = preset_prompt or user_question

if active_query:
    st.session_state["rag_chat_history"].append(
        {"role": "user", "content": active_query}
    )
    has_anom_bool: Optional[bool] = (
        True
        if anom_f == "Avec anomalies ouvertes"
        else (False if anom_f == "Sans anomalie" else None)
    )
    try:
        with st.spinner("Recherche hybride SQL + Embeddings vectoriels..."):
            rag_resp = client.query_rag(
                query=active_query,
                vendor=vendor_f.strip() or None,
                doc_type=None if dtype_f == "TOUTES" else dtype_f,
                status=None if status_f == "TOUS" else status_f,
                has_anomaly=has_anom_bool,
                rule_code=None if rule_f == "TOUTES" else rule_f,
                min_amount_ttc=min_ttc_f if min_ttc_f > 0 else None,
                max_amount_ttc=max_ttc_f if max_ttc_f > 0 else None,
                top_k=top_k_f,
            )
    except httpx.HTTPError as exc:
        st.error(f"Erreur lors de la requête RAG : {exc}")
        rag_resp = None

    if rag_resp is not None:
        st.session_state["rag_chat_history"].append(
            {
                "role": "assistant",
                "content": rag_resp["answer"],
                "meta": {
                    "embedding_model": rag_resp.get("embedding_model"),
                    "generation_mode": rag_resp.get("generation_mode"),
                    "matched_documents_count": rag_resp.get(
                        "matched_documents_count", 0
                    ),
                },
                "citations": rag_resp.get("citations", []),
            }
        )

for msg_idx, entry in enumerate(st.session_state["rag_chat_history"]):
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        meta: dict[str, Any] = entry.get("meta") or {}
        if meta:
            st.caption(
                f"🔎 `{meta.get('matched_documents_count', 0)}` dossier(s) éligible(s) • "
                f"Embeddings : `{meta.get('embedding_model')}` • Synthèse : `{meta.get('generation_mode')}`"
            )

        citations: list[dict[str, Any]] = entry.get("citations") or []
        if citations:
            with st.expander(
                f"📎 Sources & Citations Vérifiées ({len(citations)})", expanded=True
            ):
                for cit in citations:
                    c_left, c_right = st.columns([3.4, 1])
                    with c_left:
                        anom_badge = (
                            f" • 🚨 `{', '.join(cit['anomalies'])}`"
                            if cit.get("anomalies")
                            else " • ✅ `Conforme`"
                        )
                        amt_badge = (
                            f" • **{cit['amount_ttc']} {cit.get('currency') or ''}**".rstrip()
                            if cit.get("amount_ttc")
                            else ""
                        )
                        st.markdown(
                            f"**[Source {cit['source_index']}] `{cit['filename']}`** "
                            f"(`{cit.get('doc_type') or 'N/A'}` | `{cit['status']}` | "
                            f"Score `{cit['similarity_score']:.2f}`{amt_badge}{anom_badge})  \n"
                            f"ID : `{cit['document_id']}` • Fournisseur : **{cit.get('vendor_name') or 'N/A'}**  \n"
                            f"> *« {cit['exact_excerpt']} »*"
                        )
                    with c_right:
                        st.write("")
                        if st.button(
                            "🧐 Ouvrir en HITL",
                            key=f"rag_jump_{msg_idx}_{cit['source_index']}_{cit['document_id']}",
                            use_container_width=True,
                        ):
                            st.session_state["selected_doc_id"] = str(
                                cit["document_id"]
                            )
                            st.switch_page("pages/2_Validation_HITL.py")
