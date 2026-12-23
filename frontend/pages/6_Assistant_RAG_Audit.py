"""Page 6 : Assistant Chat RAG Auditeur hybride (SQL + pgvector & citations vérifiées)."""

import html
from typing import Any, Optional

import httpx
import streamlit as st
from api_client import handle_api_error, require_authenticated_client
from ui import (
    page_header,
    section_title,
    semantic_status_chip,
    sidebar_profile,
    status_chip,
)

st.set_page_config(
    page_title="Assistant RAG — DocuMind",
    page_icon=":speech_balloon:",
    layout="wide",
)
client = require_authenticated_client()
role = st.session_state.get("user_role", "AUDITOR")

sidebar_profile()
page_header(
    "Audit sémantique",
    "Assistant RAG auditeur",
    "Combine le pré-filtrage structuré SQL (fournisseur, statut, anomalies, montants) et la recherche vectorielle 256d sur les textes OCR avec citations vérifiées.",
)

if "rag_chat_history" not in st.session_state:
    st.session_state["rag_chat_history"] = []

# Initialisation par défaut des clés de filtres pour permettre une réinitialisation propre
_FILTER_DEFAULTS: dict[str, Any] = {
    "rag_vendor": "",
    "rag_dtype": "TOUTES",
    "rag_status": "TOUS",
    "rag_anom": "TOUS",
    "rag_rule": "TOUTES",
    "rag_min_ttc": 0.0,
    "rag_max_ttc": 0.0,
    "rag_top_k": 5,
}
for f_key, f_def in _FILTER_DEFAULTS.items():
    if f_key not in st.session_state:
        st.session_state[f_key] = f_def

active_filter_count = sum(
    [
        bool(str(st.session_state["rag_vendor"]).strip()),
        st.session_state["rag_dtype"] != "TOUTES",
        st.session_state["rag_status"] != "TOUS",
        st.session_state["rag_anom"] != "TOUS",
        st.session_state["rag_rule"] != "TOUTES",
        float(st.session_state["rag_min_ttc"]) > 0.0,
        float(st.session_state["rag_max_ttc"]) > 0.0,
    ]
)

expander_label = (
    f"Filtres structurés PostgreSQL ({active_filter_count} actif(s))"
    if active_filter_count > 0
    else "Filtres structurés PostgreSQL (aucun filtre actif)"
)

with st.expander(expander_label, expanded=(active_filter_count > 0)):
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        vendor_f = st.text_input(
            "Fournisseur",
            placeholder="Ex. ATLAS LOGISTIQUE",
            key="rag_vendor",
        )
    with f2:
        dtype_f = st.selectbox(
            "Classe documentaire",
            ["TOUTES", "FACTURE", "BON_COMMANDE", "RIB", "ATTESTATION"],
            key="rag_dtype",
        )
    with f3:
        status_f = st.selectbox(
            "Statut du dossier",
            ["TOUS", "NEEDS_REVIEW", "AUTO_VALIDATED", "VALIDATED", "REJECTED"],
            key="rag_status",
        )
    with f4:
        anom_f = st.selectbox(
            "Filtre anomalies",
            ["TOUS", "Avec anomalies ouvertes", "Sans anomalie"],
            key="rag_anom",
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
            key="rag_rule",
        )
    with f6:
        min_ttc_f = st.number_input(
            "Montant TTC min", min_value=0.0, step=500.0, key="rag_min_ttc"
        )
    with f7:
        max_ttc_f = st.number_input(
            "Montant TTC max (0 = illimité)",
            min_value=0.0,
            step=1000.0,
            key="rag_max_ttc",
        )
    with f8:
        top_k_f = int(
            st.slider(
                "Sources citées (Top-K)",
                min_value=1,
                max_value=10,
                key="rag_top_k",
            )
        )

    b_col1, b_col2, b_col3 = st.columns(3)
    with b_col1:
        if st.button("Réinitialiser les filtres", use_container_width=True):
            for f_key, f_def in _FILTER_DEFAULTS.items():
                st.session_state[f_key] = f_def
            st.rerun()
    with b_col2:
        if st.button("Effacer la conversation", use_container_width=True):
            st.session_state["rag_chat_history"] = []
            st.rerun()
    with b_col3:
        if role in {"ANALYST", "ADMIN"} and st.button(
            "Ré-indexer les vecteurs", use_container_width=True
        ):
            try:
                with st.spinner("Ré-indexation vectorielle en cours…"):
                    res_idx = client.reindex_rag()
                st.success(
                    f"{res_idx['indexed_documents']} document(s) indexé(s) avec `{res_idx['embedding_model']}`."
                )
            except httpx.HTTPError as exc:
                handle_api_error(exc, context="ré-indexation RAG")

section_title("Questions d'audit rapides", "1 clic")
q_col1, q_col2, q_col3 = st.columns(3)
preset_prompt: Optional[str] = None
with q_col1:
    if st.button(
        "Dossiers avec anomalies TVA / PO / doublons", use_container_width=True
    ):
        preset_prompt = "Quels documents présentent des anomalies de TVA, de doublon ou d'écart avec le bon de commande ?"
with q_col2:
    if st.button(
        "Prestations logistiques & transport routier", use_container_width=True
    ):
        preset_prompt = "Recherche les factures et lignes d'articles concernant le transport routier et la logistique."
with q_col3:
    if st.button(
        "Synthèse des RIB, IBAN et attestations fiscales", use_container_width=True
    ):
        preset_prompt = "Synthétise les coordonnées bancaires IBAN et la validité des attestations fiscales en base."

user_question = st.chat_input(
    "Posez votre question d'audit (ex. Quelles factures d'ATLAS dépassent 10 000 MAD ?)"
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
        with st.spinner("Recherche hybride SQL + Embeddings vectoriels…"):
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
        handle_api_error(exc, context="requête RAG hybride")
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

if not st.session_state["rag_chat_history"]:
    st.info(
        "Sélectionnez une question rapide ci-dessus ou saisissez votre requête d'audit dans la barre en bas de page."
    )

for msg_idx, entry in enumerate(st.session_state["rag_chat_history"]):
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        meta: dict[str, Any] = entry.get("meta") or {}
        if meta:
            st.caption(
                f"{meta.get('matched_documents_count', 0)} dossier(s) éligible(s) · "
                f"Embeddings : `{meta.get('embedding_model')}` · Synthèse : `{meta.get('generation_mode')}`"
            )

        citations: list[dict[str, Any]] = entry.get("citations") or []
        if citations:
            with st.expander(
                f"Sources & citations vérifiées ({len(citations)})", expanded=True
            ):
                for cit in citations:
                    c_left, c_right = st.columns([3.5, 1], gap="medium")
                    with c_left:
                        anom_list = cit.get("anomalies") or []
                        anom_chip = (
                            status_chip(", ".join(anom_list), "danger")
                            if anom_list
                            else status_chip("Conforme", "ok")
                        )
                        amt_str = (
                            f"{cit['amount_ttc']} {cit.get('currency') or ''}".strip()
                            if cit.get("amount_ttc")
                            else ""
                        )
                        amt_chip = status_chip(amt_str, "neutral") if amt_str else ""
                        sim_pct = float(cit.get("similarity_score", 0.0) or 0.0) * 100.0
                        chips_row = " ".join(
                            [
                                status_chip(str(cit.get("doc_type") or "N/A"), "info"),
                                semantic_status_chip(cit.get("status")),
                                status_chip(f"Similarité {sim_pct:.0f} %", "neutral"),
                                amt_chip,
                                anom_chip,
                            ]
                        )
                        excerpt = html.escape(str(cit.get("exact_excerpt") or ""))
                        st.markdown(
                            (
                                '<div class="dm-citation-card">'
                                '<div class="dm-citation-top">'
                                f'<span class="dm-citation-title">[Source {html.escape(str(cit["source_index"]))}] '
                                f'{html.escape(str(cit["filename"]))}</span>'
                                f"{chips_row}"
                                "</div>"
                                '<div class="dm-citation-meta">'
                                f'ID {html.escape(str(cit["document_id"])[:8])}… · '
                                f'Fournisseur : <strong>{html.escape(str(cit.get("vendor_name") or "N/A"))}</strong>'
                                "</div>"
                                f'<blockquote class="dm-citation-quote">« {excerpt} »</blockquote>'
                                "</div>"
                            ),
                            unsafe_allow_html=True,
                        )
                    with c_right:
                        st.write("")
                        st.write("")
                        if st.button(
                            "Inspecter en HITL →",
                            key=f"rag_jump_{msg_idx}_{cit['source_index']}_{cit['document_id']}",
                            use_container_width=True,
                            type="primary",
                        ):
                            st.session_state["selected_doc_id"] = str(
                                cit["document_id"]
                            )
                            st.switch_page("pages/2_Validation_HITL.py")
