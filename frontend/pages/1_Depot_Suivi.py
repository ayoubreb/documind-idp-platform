"""Page 1 : Dépôt unitaire/lot, exécution pipeline IA & file de suivi filtrable."""

import httpx
import pandas as pd
import streamlit as st
from api_client import require_authenticated_client
from ui import page_header, section_title, sidebar_profile

st.set_page_config(
    page_title="Dépôt & Suivi — DocuMind",
    page_icon=":inbox_tray:",
    layout="wide",
)
client = require_authenticated_client()
role = st.session_state.get("user_role", "ANALYST")

sidebar_profile()
page_header(
    "Ingestion",
    "Dépôt & file de traitement",
    "Soumettez les pièces fournisseurs, lancez le pipeline Vision/OCR et suivez le statut de chaque dossier.",
)

if role in {"ANALYST", "ADMIN"}:
    section_title("Nouveau dépôt", "PDF · PNG · JPG ≤ 15 Mo")
    with st.expander("Configurer et envoyer des documents", expanded=True):
        col_cfg1, col_cfg2, col_cfg3, col_cfg4 = st.columns(4)
        with col_cfg1:
            ocr_choice = st.selectbox("Moteur OCR", ["tesseract", "paddle"], index=0)
        with col_cfg2:
            llm_choice = st.selectbox(
                "Extracteur structuré", ["ollama", "gemini", "regex"], index=0
            )
        with col_cfg3:
            vlm_choice = st.checkbox(
                "Vision multimodale (VLM)",
                value=True,
                disabled=(llm_choice == "regex"),
                help="Envoie les images des pages et le texte OCR à Gemini Vision / Ollama VLM.",
            )
        with col_cfg4:
            auto_run = st.checkbox("Lancer le pipeline immédiatement", value=True)

        split_bundle_mode = st.checkbox(
            "Mode liasse PDF multi-documents (découpage page par page)",
            value=False,
            help="Découpe un PDF multi-pièces (facture + PO + RIB + attestation) en sous-dossiers distincts.",
        )

        uploaded_files = st.file_uploader(
            "Glissez-déposez les pièces (factures, PO, RIB, attestations)",
            type=["pdf", "png", "jpg", "jpeg"],
            accept_multiple_files=True,
        )

        if uploaded_files and st.button(
            "Envoyer et analyser", type="primary", use_container_width=True
        ):
            for up in uploaded_files:
                raw = up.getvalue()
                mime = up.type or "application/octet-stream"

                if split_bundle_mode and up.name.lower().endswith(".pdf"):
                    try:
                        with st.spinner(f"Découpage de la liasse {up.name}…"):
                            split_res = client.split_upload_bundle(
                                filename=up.name,
                                content=raw,
                                auto_process=auto_run,
                                ocr=ocr_choice,
                                llm=llm_choice,
                                vlm=(vlm_choice and llm_choice != "regex"),
                            )
                        st.success(
                            f"Liasse **{up.name}** découpée en **{split_res['total_segments']}** sous-document(s)."
                        )
                        if split_res.get("segments"):
                            st.dataframe(
                                pd.DataFrame(split_res["segments"]),
                                use_container_width=True,
                                hide_index=True,
                            )
                    except httpx.TimeoutException:
                        st.error(
                            f"Délai dépassé pour **{up.name}**. "
                            "Sur un poste 8 Go sans GPU, préférez l'extracteur `regex` ou un modèle Ollama léger."
                        )
                    except httpx.HTTPError as exc:
                        st.error(f"Erreur lors du découpage de **{up.name}** : {exc}")
                    continue

                resp = client.upload_document(up.name, raw, mime)
                if resp.status_code == 409:
                    st.warning(
                        f"**{up.name}** rejeté (HTTP 409) : {resp.json().get('detail')}"
                    )
                    continue
                if not resp.is_success:
                    st.error(f"**{up.name}** — erreur {resp.status_code} : {resp.text}")
                    continue

                up_data = resp.json()
                doc_id = up_data["document_id"]
                st.toast(f"{up.name} enregistré ({doc_id[:8]}…)")

                if auto_run:
                    try:
                        with st.spinner(f"Analyse de {up.name}…"):
                            proc = client.process_document(
                                doc_id,
                                ocr=ocr_choice,
                                llm=llm_choice,
                                vlm=(vlm_choice and llm_choice != "regex"),
                            )
                        badge = (
                            "STP · AUTO_VALIDATED"
                            if proc["status"] == "AUTO_VALIDATED"
                            else "HITL · NEEDS_REVIEW"
                        )
                        n_lines = len(
                            (proc.get("extracted_data") or {}).get("line_items") or []
                        )
                        lines_tag = f" · Lignes : **{n_lines}**" if n_lines else ""
                        st.info(
                            f"**{up.name}** → `{proc['doc_type']}` · "
                            f"`S_global = {proc['global_confidence']:.2f}` · {badge} · "
                            f"Anomalies : **{len(proc['anomalies'])}**{lines_tag} · "
                            f"`{proc['processing_time_ms']} ms`"
                        )
                    except httpx.TimeoutException:
                        st.error(
                            f"Délai HTTP dépassé pour **{up.name}** "
                            "(le traitement peut continuer côté serveur)."
                        )
                    except httpx.HTTPError as exc:
                        st.error(f"Erreur pipeline sur **{up.name}** : {exc}")
else:
    st.info(
        "Profil **AUDITOR** en lecture seule : le dépôt de documents est désactivé."
    )

section_title("File de traitement", "Filtres multi-critères")

f_col1, f_col2, f_col3, f_col4 = st.columns(4)
with f_col1:
    status_opt = st.selectbox(
        "Statut",
        ["TOUS", "NEEDS_REVIEW", "AUTO_VALIDATED", "VALIDATED", "REJECTED", "PENDING"],
    )
with f_col2:
    type_opt = st.selectbox(
        "Classe documentaire",
        ["TOUTES", "FACTURE", "BON_COMMANDE", "RIB", "ATTESTATION", "AUTRE"],
    )
with f_col3:
    anom_opt = st.selectbox(
        "Anomalies actives", ["TOUS", "Avec anomalies", "Sans anomalie"]
    )
with f_col4:
    vendor_query = st.text_input(
        "Fournisseur / fichier", placeholder="Ex. ATLAS LOGISTIQUE"
    )

listing = client.list_documents(
    status=None if status_opt == "TOUS" else status_opt,
    doc_type=None if type_opt == "TOUTES" else type_opt,
    has_anomaly=(
        True
        if anom_opt == "Avec anomalies"
        else (False if anom_opt == "Sans anomalie" else None)
    ),
    vendor=vendor_query or None,
    limit=100,
)

items = listing.get("items", [])
st.caption(f"{listing.get('total', 0)} document(s) correspondant aux filtres.")

if not items:
    st.info("Aucun document dans la file pour les critères sélectionnés.")
else:
    df = pd.DataFrame(items)
    display_cols = [
        "filename",
        "doc_type",
        "status",
        "vendor_name",
        "global_confidence",
        "anomaly_count",
        "critical_anomaly_count",
        "processing_time_ms",
        "created_at",
    ]
    st.dataframe(
        df[[c for c in display_cols if c in df.columns]],
        use_container_width=True,
        hide_index=True,
    )

    sel_col1, sel_col2 = st.columns([3, 1])
    with sel_col1:
        options = {
            f"{it['filename']} — {it['status']} "
            f"(S={it['global_confidence'] or 0:.2f}, Anomalies={it['anomaly_count']})": it[
                "id"
            ]
            for it in items
        }
        chosen_label = st.selectbox(
            "Dossier à ouvrir dans le poste HITL", list(options.keys())
        )
    with sel_col2:
        st.write("")
        st.write("")
        if st.button("Ouvrir en HITL", use_container_width=True, type="primary"):
            st.session_state["selected_doc_id"] = options[chosen_label]
            st.switch_page("pages/2_Validation_HITL.py")
