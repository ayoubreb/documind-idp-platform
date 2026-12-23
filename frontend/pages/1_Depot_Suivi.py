"""Page 1 : Dépôt unitaire/lot, exécution pipeline IA & file de suivi filtrable."""

from typing import Any

import httpx
import pandas as pd
import streamlit as st
from api_client import handle_api_error, require_authenticated_client
from ui import (
    empty_state,
    kpi_strip,
    page_header,
    section_title,
    sidebar_profile,
)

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
    "Soumettez les pièces fournisseurs, lancez le pipeline Vision/OCR et pilotez la file de conformité.",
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
            f"Envoyer et analyser ({len(uploaded_files)} fichier(s))",
            type="primary",
            use_container_width=True,
        ):
            progress = st.progress(0.0, text="Initialisation du lot…")
            batch_rows: list[dict[str, Any]] = []
            last_doc_id: str | None = None
            total_files = len(uploaded_files)

            for idx, up in enumerate(uploaded_files, start=1):
                raw = up.getvalue()
                mime = up.type or "application/octet-stream"
                progress.progress(
                    (idx - 1) / total_files,
                    text=f"Traitement ({idx}/{total_files}) : {up.name}…",
                )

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
                            first_seg_id = split_res["segments"][0].get("document_id")
                            if first_seg_id:
                                last_doc_id = str(first_seg_id)
                    except httpx.TimeoutException:
                        st.error(
                            f"Délai dépassé pour **{up.name}**. "
                            "Sur un poste sans GPU, préférez l'extracteur `regex` ou un modèle Ollama léger."
                        )
                    except httpx.HTTPError as exc:
                        handle_api_error(exc, context=f"découpage de {up.name}")
                    continue

                try:
                    resp = client.upload_document(up.name, raw, mime)
                except httpx.HTTPError as exc:
                    handle_api_error(exc, context=f"envoi de {up.name}")
                    continue

                if resp.status_code == 409:
                    st.warning(
                        f"**{up.name}** rejeté (doublon SHA-256) : {resp.json().get('detail')}"
                    )
                    batch_rows.append(
                        {
                            "Fichier": up.name,
                            "Classe": "—",
                            "Statut": "DUPLICATE (409)",
                            "Confiance": 0.0,
                            "Anomalies": 0,
                            "Latence (ms)": 0,
                        }
                    )
                    continue
                if not resp.is_success:
                    st.error(f"**{up.name}** — erreur {resp.status_code} : {resp.text}")
                    continue

                up_data = resp.json()
                doc_id = up_data["document_id"]
                last_doc_id = str(doc_id)
                st.toast(f"{up.name} enregistré ({doc_id[:8]}…)")

                if auto_run:
                    try:
                        with st.spinner(f"Analyse IA de {up.name}…"):
                            proc = client.process_document(
                                doc_id,
                                ocr=ocr_choice,
                                llm=llm_choice,
                                vlm=(vlm_choice and llm_choice != "regex"),
                            )
                        n_lines = len(
                            (proc.get("extracted_data") or {}).get("line_items") or []
                        )
                        batch_rows.append(
                            {
                                "Fichier": up.name,
                                "Classe": proc.get("doc_type") or "N/A",
                                "Statut": proc.get("status") or "PENDING",
                                "Confiance": float(
                                    proc.get("global_confidence") or 0.0
                                ),
                                "Anomalies": len(proc.get("anomalies") or []),
                                "Lignes": n_lines,
                                "Latence (ms)": int(
                                    proc.get("processing_time_ms") or 0
                                ),
                            }
                        )
                    except httpx.TimeoutException:
                        st.error(
                            f"Délai HTTP dépassé pour **{up.name}** "
                            "(le traitement peut continuer côté serveur)."
                        )
                    except httpx.HTTPError as exc:
                        handle_api_error(exc, context=f"pipeline IA sur {up.name}")
                else:
                    batch_rows.append(
                        {
                            "Fichier": up.name,
                            "Classe": "PENDING",
                            "Statut": "PENDING",
                            "Confiance": 0.0,
                            "Anomalies": 0,
                            "Lignes": 0,
                            "Latence (ms)": 0,
                        }
                    )

            progress.progress(1.0, text="Lot terminé.")
            if batch_rows:
                st.session_state["last_batch_results"] = batch_rows
                st.session_state["last_uploaded_doc_id"] = last_doc_id

    if st.session_state.get("last_batch_results"):
        with st.container():
            st.markdown("##### Synthèse du dernier envoi")
            st.dataframe(
                pd.DataFrame(st.session_state["last_batch_results"]),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Confiance": st.column_config.ProgressColumn(
                        "Score S_global", min_value=0.0, max_value=1.0, format="%.2f"
                    ),
                },
            )
            if st.session_state.get("last_uploaded_doc_id"):
                if st.button(
                    "Inspecter le dernier document dans le poste HITL →",
                    key="jump_last_uploaded",
                ):
                    st.session_state["selected_doc_id"] = st.session_state[
                        "last_uploaded_doc_id"
                    ]
                    st.switch_page("pages/2_Validation_HITL.py")
else:
    st.info(
        "Profil **AUDITOR** en lecture seule : le dépôt de documents est désactivé."
    )

section_title("File de traitement", "Filtres multi-critères")

f_col1, f_col2, f_col3, f_col4, f_col5 = st.columns([1.2, 1.2, 1.2, 1.6, 0.7])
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
with f_col5:
    st.write("")
    st.write("")
    if st.button("Actualiser", use_container_width=True):
        st.rerun()

try:
    listing = client.list_documents(
        status=None if status_opt == "TOUS" else status_opt,
        doc_type=None if type_opt == "TOUTES" else type_opt,
        has_anomaly=(
            True
            if anom_opt == "Avec anomalies"
            else (False if anom_opt == "Sans anomalie" else None)
        ),
        vendor=vendor_query.strip() or None,
        limit=100,
    )
except Exception as exc:
    handle_api_error(exc, context="chargement de la file documentaire")
    st.stop()

items = listing.get("items", [])
total_filtered = int(listing.get("total", len(items)) or 0)

n_review = sum(1 for it in items if it.get("status") == "NEEDS_REVIEW")
n_stp = sum(1 for it in items if it.get("status") == "AUTO_VALIDATED")
n_val = sum(1 for it in items if it.get("status") == "VALIDATED")
n_anom = sum(1 for it in items if int(it.get("anomaly_count") or 0) > 0)

kpi_strip(
    [
        {
            "label": "Résultats affichés",
            "value": f"{len(items)} / {total_filtered}",
            "sub": "Selon les filtres actifs",
            "tone": "neutral",
        },
        {
            "label": "À réviser (HITL)",
            "value": str(n_review),
            "sub": "Priorité back-office",
            "tone": "warn" if n_review > 0 else "ok",
        },
        {
            "label": "Auto-validés (STP)",
            "value": str(n_stp),
            "sub": f"+ {n_val} validé(s) HITL",
            "tone": "ok",
        },
        {
            "label": "Avec anomalies",
            "value": str(n_anom),
            "sub": "Règles R1–R9 déclenchées",
            "tone": "danger" if n_anom > 0 else "ok",
        },
    ]
)

if not items:
    empty_state(
        "Aucun document pour ces critères",
        "Modifiez les filtres ci-dessus ou déposez un nouveau justificatif fournisseur.",
    )
else:
    df = pd.DataFrame(items)
    if "global_confidence" in df.columns:
        df["global_confidence"] = df["global_confidence"].fillna(0.0).astype(float)
    if "created_at" in df.columns:
        df["created_at"] = (
            df["created_at"].astype(str).str.slice(0, 19).str.replace("T", " ")
        )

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
        column_config={
            "filename": st.column_config.TextColumn("Fichier"),
            "doc_type": st.column_config.TextColumn("Classe"),
            "status": st.column_config.TextColumn("Statut"),
            "vendor_name": st.column_config.TextColumn("Fournisseur"),
            "global_confidence": st.column_config.ProgressColumn(
                "Confiance S_global", min_value=0.0, max_value=1.0, format="%.2f"
            ),
            "anomaly_count": st.column_config.NumberColumn("Anomalies", format="%d"),
            "critical_anomaly_count": st.column_config.NumberColumn(
                "Critiques", format="%d"
            ),
            "processing_time_ms": st.column_config.NumberColumn(
                "Latence (ms)", format="%d"
            ),
            "created_at": st.column_config.TextColumn("Déposé le"),
        },
    )

    item_by_id = {str(it["id"]): it for it in items}
    options = {
        f"[{it['status']}] {it['filename']} · {it.get('doc_type') or 'N/A'} "
        f"(S={float(it.get('global_confidence') or 0.0):.2f}, Anomalies={it.get('anomaly_count', 0)})": str(
            it["id"]
        )
        for it in items
    }
    sel_col1, sel_col2, sel_col3 = st.columns([2.8, 1.1, 1.1])
    with sel_col1:
        chosen_label = st.selectbox(
            "Action rapide sur un dossier", list(options.keys())
        )
    chosen_id = options[chosen_label]
    chosen_item = item_by_id[chosen_id]

    with sel_col2:
        st.write("")
        st.write("")
        if st.button("Ouvrir en HITL →", use_container_width=True, type="primary"):
            st.session_state["selected_doc_id"] = chosen_id
            st.switch_page("pages/2_Validation_HITL.py")

    with sel_col3:
        st.write("")
        st.write("")
        can_process = (
            role in {"ANALYST", "ADMIN"} and chosen_item.get("status") == "PENDING"
        )
        if st.button(
            "Traiter (PENDING)",
            use_container_width=True,
            disabled=not can_process,
        ):
            try:
                with st.spinner("Exécution du pipeline IA…"):
                    client.process_document(chosen_id)
                st.toast("Document traité avec succès.")
                st.rerun()
            except Exception as exc:
                handle_api_error(exc, context="traitement du document")
