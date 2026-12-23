"""Page 2 : Poste de validation humaine côte à côte HITL."""

import html
from decimal import Decimal, InvalidOperation
from typing import Any, Optional

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st
from api_client import handle_api_error, require_authenticated_client
from ui import (
    confidence_bar,
    empty_state,
    page_header,
    section_title,
    semantic_status_chip,
    sidebar_profile,
    status_chip,
    style_plotly,
)

st.set_page_config(
    page_title="Validation HITL — DocuMind",
    page_icon=":mag:",
    layout="wide",
)
client = require_authenticated_client()
role = st.session_state.get("user_role", "ANALYST")

sidebar_profile()
page_header(
    "Contrôle humain",
    "Poste de validation HITL",
    "Comparez la pièce annotée, les données extraites, la forensique ELA et les anomalies avant de trancher.",
)

query_doc_id = st.query_params.get("doc_id")
if query_doc_id:
    st.session_state["selected_doc_id"] = query_doc_id

only_pending_toggle = st.toggle(
    "Afficher uniquement la file prioritaire à réviser (NEEDS_REVIEW)",
    value=False,
    key="hitl_only_pending",
)

try:
    listing = client.list_documents(
        status="NEEDS_REVIEW" if only_pending_toggle else None,
        limit=100,
    )
except Exception as exc:
    handle_api_error(exc, context="chargement des dossiers HITL")
    st.stop()

items = listing.get("items", [])
if not items:
    if only_pending_toggle:
        empty_state(
            "File HITL vide",
            "Aucun dossier en statut NEEDS_REVIEW. Désactivez le filtre prioritaire pour consulter les dossiers déjà traités.",
        )
    else:
        empty_state(
            "Aucun document disponible",
            "Déposez d'abord une facture, un bon de commande, un RIB ou une attestation dans Dépôt & Suivi.",
            cta_label="Aller dans Dépôt & Suivi →",
            target_page="pages/1_Depot_Suivi.py",
        )
    st.stop()

doc_map = {
    f"[{it['status']}] {it['filename']} ({it['doc_type'] or 'N/A'} · S={float(it.get('global_confidence') or 0.0):.2f})": str(
        it["id"]
    )
    for it in items
}
doc_ids = list(doc_map.values())
doc_labels = list(doc_map.keys())
id_to_index = {d_id: idx for idx, d_id in enumerate(doc_ids)}
default_idx = id_to_index.get(str(st.session_state.get("selected_doc_id", "")), 0)

nav_prev, nav_sel, nav_next = st.columns([0.9, 3.6, 0.9], gap="small")
with nav_prev:
    st.write("")
    st.write("")
    if st.button("← Précédent", use_container_width=True, disabled=(default_idx <= 0)):
        st.session_state["selected_doc_id"] = doc_ids[max(0, default_idx - 1)]
        st.rerun()
with nav_sel:
    selected_label = st.selectbox(
        f"Dossier en cours d'inspection ({default_idx + 1} / {len(doc_ids)})",
        doc_labels,
        index=default_idx,
    )
with nav_next:
    st.write("")
    st.write("")
    if st.button(
        "Suivant →",
        use_container_width=True,
        disabled=(default_idx >= len(doc_ids) - 1),
    ):
        st.session_state["selected_doc_id"] = doc_ids[
            min(len(doc_ids) - 1, default_idx + 1)
        ]
        st.rerun()

doc_id = doc_map[selected_label]
st.session_state["selected_doc_id"] = doc_id

try:
    detail = client.get_document(doc_id)
except Exception as exc:
    handle_api_error(exc, context="chargement du dossier détaillé")
    st.stop()

doc_info = detail["document"]
extraction = detail.get("extraction")
anomalies = detail.get("anomalies", [])
source_data: dict[str, Any] = (
    (extraction.get("validated_data") or extraction.get("extracted_data") or {})
    if extraction
    else {}
)
fraud_info = (extraction or {}).get("fraud_analysis") or {}
f_level = fraud_info.get("risk_level")

banner_chips = " ".join(
    [
        status_chip(str(doc_info.get("doc_type") or "NON CLASSÉ"), "info"),
        semantic_status_chip(doc_info.get("status")),
        semantic_status_chip(f_level) if f_level else "",
        (
            status_chip(f"{len(anomalies)} anomalie(s)", "danger")
            if anomalies
            else status_chip("0 anomalie", "ok")
        ),
    ]
)
latency_txt = (
    f"{int(doc_info['processing_time_ms'])} ms"
    if doc_info.get("processing_time_ms") is not None
    else "—"
)
st.markdown(
    (
        '<div class="dm-dossier-banner">'
        f'<div><strong>{html.escape(str(doc_info["filename"]))}</strong> '
        f'<span style="color:#5C6570;font-size:.82rem;">· ID {html.escape(doc_id[:8])}… · {html.escape(latency_txt)}</span></div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:.4rem;">{banner_chips}</div>'
        "</div>"
    ),
    unsafe_allow_html=True,
)

col_preview, col_form = st.columns([1.12, 1.05], gap="large")

with col_preview:
    section_title("Aperçu & forensique", doc_info["filename"])
    page_count = client.get_page_count(doc_id)
    view_mode = st.radio(
        "Mode d'inspection",
        ["Bounding boxes IA", "Forensique ELA", "Document original"],
        horizontal=True,
    )
    ctrl_c1, ctrl_c2 = st.columns([1, 2])
    with ctrl_c1:
        page_idx = 0
        if page_count > 1:
            page_idx = int(
                st.number_input(
                    "Page", min_value=1, max_value=page_count, value=1, step=1
                )
                - 1
            )
        else:
            st.caption("Page 1 / 1")
    with ctrl_c2:
        scalar_keys = [k for k in source_data.keys() if k != "line_items"]
        hl_choices = ["(Tous les champs)", *scalar_keys]
        if source_data.get("line_items"):
            hl_choices.append("line_items")
        hl_selected = st.selectbox(
            "Cibler un champ",
            hl_choices,
            index=0,
            disabled=(view_mode != "Bounding boxes IA" or extraction is None),
        )
        hl_param: Optional[str] = (
            None if hl_selected == "(Tous les champs)" else hl_selected
        )

    try:
        if view_mode == "Forensique ELA":
            png_bytes = client.get_ela_heatmap_png(doc_id, page=page_idx)
            st.image(png_bytes, use_container_width=True)
            st.caption(
                "Carte thermique ELA — les zones contrastées ou cadres « ZONE SUSPECTE » "
                "peuvent indiquer une retouche locale."
            )
        else:
            show_bboxes = view_mode == "Bounding boxes IA" and extraction is not None
            png_bytes = client.get_preview_png(
                doc_id,
                page=page_idx,
                annotated=show_bboxes,
                highlight_field=hl_param,
            )
            st.image(png_bytes, use_container_width=True)
            if show_bboxes:
                st.caption(
                    "Vert ≥ 0,85 · Orange < 0,85 (à vérifier) · Accent = champ ciblé"
                )
    except Exception as exc:
        st.warning(f"Aperçu image indisponible : {exc}")

    if fraud_info:
        with st.expander("Anti-fraude ML, SHAP & forensique", expanded=True):
            f_score = float(fraud_info.get("fraud_risk_score", 0.0) or 0.0)
            forensics = fraud_info.get("forensics") or {}
            t_score = float(forensics.get("tamper_score", 0.0) or 0.0)
            val_metrics = fraud_info.get("validation_metrics") or {}

            fc1, fc2, fc3 = st.columns(3)
            fc1.metric(
                "Risque fraude ML",
                f"{f_score * 100:.1f} %",
                delta=str(f_level or "LOW"),
                delta_color="inverse",
            )
            fc2.metric("Score forensique", f"{t_score * 100:.1f} %")
            fc3.metric(
                "ROC-AUC modèle", f"{float(val_metrics.get('roc_auc', 0.0)):.3f}"
            )

            for flag_msg in forensics.get("metadata_flags") or []:
                st.warning(f"Indice forensique : {flag_msg}")

            shap_rows = fraud_info.get("shap_contributions") or []
            if shap_rows:
                df_shap = pd.DataFrame(shap_rows).sort_values(
                    "abs_impact", ascending=True
                )
                df_shap["Effet"] = df_shap["shap_value"].apply(
                    lambda v: "Hausse du risque" if v >= 0 else "Baisse du risque"
                )
                fig_shap = px.bar(
                    df_shap,
                    x="shap_value",
                    y="label",
                    color="Effet",
                    orientation="h",
                    hover_data=["feature_value", "shap_value"],
                    color_discrete_map={
                        "Hausse du risque": "#B42318",
                        "Baisse du risque": "#1F6B4A",
                    },
                    title=f"Contributions Shapley (baseline = {float(fraud_info.get('base_value', 0.0)):.3f})",
                )
                style_plotly(fig_shap, height=310)
                fig_shap.update_layout(
                    xaxis_title="Impact SHAP",
                    yaxis_title="",
                    legend_title_text="",
                )
                st.plotly_chart(fig_shap, use_container_width=True)

            sup_key = fraud_info.get("supplier_key")
            if sup_key and st.button(
                "Ouvrir le dossier fournisseur 360° →", use_container_width=True
            ):
                st.session_state["selected_supplier_key"] = sup_key
                st.switch_page("pages/4_Fournisseurs_360.py")

    if extraction and extraction.get("raw_ocr_text"):
        with st.expander(
            f"Texte OCR brut ({extraction.get('ocr_engine', 'ocr')} · `{extraction.get('model_version', '')}`)"
        ):
            st.code(extraction["raw_ocr_text"], language="text")

with col_form:
    section_title("Conformité & données", doc_info.get("status") or "")
    global_conf = float(doc_info.get("global_confidence") or 0.0)
    confidence_bar("Score de confiance global (S_global)", global_conf, threshold=0.85)

    al_meta = fraud_info.get("active_learning") or {}
    if al_meta:
        conf_stp = al_meta.get("conformal_stp") or {}
        fs_cnt = int(al_meta.get("few_shot_examples_used", 0) or 0)
        c_set = ", ".join(conf_stp.get("conformal_set") or [])
        c_prob = float(conf_stp.get("calibrated_stp_prob", 0.0) or 0.0)
        st.caption(
            f"Active Learning · Classifieur `{al_meta.get('classifier_version', 'v2')}` · "
            f"Few-shot : **{fs_cnt}**"
            + (
                f" (`{al_meta['matched_vendor_memory']}`)"
                if al_meta.get("matched_vendor_memory")
                else ""
            )
            + f" · Conformal STP : `{c_set}` (p = {c_prob:.2f})"
        )

    resolved_ids: list[str] = []
    if anomalies:
        anom_head_l, anom_head_r = st.columns([2.2, 1])
        with anom_head_l:
            st.error(f"{len(anomalies)} anomalie(s) détectée(s) par le moteur R1–R9")
        with anom_head_r:
            if role != "AUDITOR" and len(anomalies) > 1:
                if st.button(
                    "Tout marquer résolu",
                    key=f"resolve_all_{doc_id}",
                    use_container_width=True,
                ):
                    for anom in anomalies:
                        st.session_state[f"anom_{doc_id}_{anom['id']}"] = True
                    st.rerun()

        for anom in anomalies:
            sev = anom["severity"]
            prefix = "[CRITIQUE]" if sev == "CRITICAL" else f"[{sev}]"
            checked = st.checkbox(
                f"{prefix} **{anom['rule_code']}** — {anom['description']}",
                value=bool(anom.get("resolved")),
                key=f"anom_{doc_id}_{anom['id']}",
                disabled=(role == "AUDITOR"),
            )
            if checked and anom.get("id"):
                resolved_ids.append(str(anom["id"]))
    else:
        st.success("Aucune anomalie métier ou statistique détectée.")

    st.divider()
    if extraction is None:
        st.warning("Ce document n'a pas encore été traité par le pipeline.")
        if role in {"ANALYST", "ADMIN"} and st.button(
            "Lancer le traitement maintenant", type="primary"
        ):
            try:
                with st.spinner("Traitement IA en cours…"):
                    client.process_document(doc_id)
                st.rerun()
            except Exception as exc:
                handle_api_error(exc, context="traitement du document")
    else:
        doc_classes_all = ["FACTURE", "BON_COMMANDE", "RIB", "ATTESTATION", "AUTRE"]
        cur_dtype = doc_info.get("doc_type") or "AUTRE"
        dtype_idx = (
            doc_classes_all.index(cur_dtype) if cur_dtype in doc_classes_all else 4
        )
        selected_doc_type = st.selectbox(
            "Classe documentaire validée (alimente l'Active Learning)",
            doc_classes_all,
            index=dtype_idx,
            disabled=(role == "AUDITOR"),
        )

        # Sépare les champs à faible confiance (< 0.80) pour les remonter en priorité
        low_conf_fields: list[tuple[str, Any]] = []
        high_conf_fields: list[tuple[str, Any]] = []
        for field_key, field_node in source_data.items():
            if field_key == "line_items":
                continue
            conf = (
                float(field_node.get("confidence", 0.0) or 0.0)
                if isinstance(field_node, dict)
                else 1.0
            )
            if conf < 0.80:
                low_conf_fields.append((field_key, field_node))
            else:
                high_conf_fields.append((field_key, field_node))

        edited_payload: dict[str, Any] = {}

        def _render_field_grid(entries: list[tuple[str, Any]], urgent: bool) -> None:
            for row_i in range(0, len(entries), 2):
                pair = entries[row_i : row_i + 2]
                grid_cols = st.columns(2, gap="small")
                for col, (field_key, field_node) in zip(grid_cols, pair):
                    if isinstance(field_node, dict):
                        cur_val = field_node.get("value")
                        conf = float(field_node.get("confidence", 0.0) or 0.0)
                        quote = field_node.get("source_quote")
                        bbox = field_node.get("bbox")
                        node_page = field_node.get("page")
                    else:
                        cur_val = field_node
                        conf = 1.0
                        quote = None
                        bbox = None
                        node_page = None

                    pin = " · ancré" if bbox else ""
                    label = (
                        f"[Vérifier] {field_key}{pin} ({conf:.2f})"
                        if urgent
                        else f"{field_key}{pin} ({conf:.2f})"
                    )
                    with col:
                        new_str = st.text_input(
                            label,
                            value="" if cur_val is None else str(cur_val),
                            help=f"Extrait source : {quote}" if quote else None,
                            key=f"fld_{doc_id}_{field_key}",
                            disabled=(role == "AUDITOR"),
                        )
                    updated_field: dict[str, Any] = {
                        "value": (new_str.strip() if new_str.strip() != "" else None),
                        "confidence": (
                            1.0 if new_str.strip() != str(cur_val or "") else conf
                        ),
                        "source_quote": quote,
                    }
                    if bbox is not None:
                        updated_field["bbox"] = bbox
                    if node_page is not None:
                        updated_field["page"] = node_page
                    edited_payload[field_key] = updated_field

        if low_conf_fields:
            st.warning(
                f"{len(low_conf_fields)} champ(s) à confiance locale < 0,80 — vérification prioritaire :"
            )
            _render_field_grid(low_conf_fields, urgent=True)
            st.markdown("##### Autres champs extraits")
            _render_field_grid(high_conf_fields, urgent=False)
        else:
            st.caption("Tous les champs extraits ont une confiance locale ≥ 0,80.")
            _render_field_grid(high_conf_fields, urgent=False)

        if (
            doc_info.get("doc_type") in {"FACTURE", "BON_COMMANDE"}
            or "line_items" in source_data
        ):
            st.divider()
            st.markdown("##### Lignes d'articles")
            raw_items: list[dict[str, Any]] = (
                source_data.get("line_items")
                if isinstance(source_data.get("line_items"), list)
                else []
            )
            df_rows = [
                {
                    "description": str(it.get("description", "")),
                    "quantity": float(it.get("quantity", 1.0) or 1.0),
                    "unit_price_ht": float(it.get("unit_price_ht", 0.0) or 0.0),
                    "tva_rate": (
                        float(it["tva_rate"])
                        if it.get("tva_rate") not in (None, "")
                        else None
                    ),
                    "line_total_ht": float(it.get("line_total_ht", 0.0) or 0.0),
                }
                for it in raw_items
                if isinstance(it, dict)
            ]
            items_df = pd.DataFrame(
                df_rows,
                columns=[
                    "description",
                    "quantity",
                    "unit_price_ht",
                    "tva_rate",
                    "line_total_ht",
                ],
            )
            edited_df = st.data_editor(
                items_df,
                num_rows="dynamic" if role != "AUDITOR" else "fixed",
                use_container_width=True,
                disabled=(role == "AUDITOR"),
                key=f"lines_editor_{doc_id}",
                column_config={
                    "description": st.column_config.TextColumn(
                        "Désignation", required=True
                    ),
                    "quantity": st.column_config.NumberColumn(
                        "Qté", format="%.2f", min_value=0.0
                    ),
                    "unit_price_ht": st.column_config.NumberColumn(
                        "PU HT", format="%.2f"
                    ),
                    "tva_rate": st.column_config.NumberColumn("TVA %", format="%.1f"),
                    "line_total_ht": st.column_config.NumberColumn(
                        "Total HT", format="%.2f"
                    ),
                },
            )

            rebuilt_items: list[dict[str, Any]] = []
            sum_lines = Decimal("0.00")
            for r_idx, row in edited_df.iterrows():
                desc_val = str(row.get("description") or "").strip()
                if not desc_val or desc_val.lower() == "nan":
                    continue
                qty_d = Decimal(str(row.get("quantity") or 0)).quantize(Decimal("0.01"))
                pu_d = Decimal(str(row.get("unit_price_ht") or 0)).quantize(
                    Decimal("0.01")
                )
                tot_d = Decimal(str(row.get("line_total_ht") or 0)).quantize(
                    Decimal("0.01")
                )
                tva_raw_cell = row.get("tva_rate")
                tva_str: Optional[str] = None
                if tva_raw_cell is not None and not pd.isna(tva_raw_cell):
                    tva_str = (
                        f"{Decimal(str(tva_raw_cell)).quantize(Decimal('0.01')):.2f}"
                    )

                prev_meta = (
                    raw_items[int(r_idx)]
                    if isinstance(r_idx, int) and 0 <= int(r_idx) < len(raw_items)
                    else {}
                )
                item_out: dict[str, Any] = {
                    "description": desc_val,
                    "quantity": f"{qty_d:.2f}",
                    "unit_price_ht": f"{pu_d:.2f}",
                    "tva_rate": tva_str,
                    "line_total_ht": f"{tot_d:.2f}",
                    "confidence": float(prev_meta.get("confidence", 0.95) or 0.95),
                    "source_quote": prev_meta.get("source_quote") or desc_val,
                    "page": prev_meta.get("page", 0),
                }
                if prev_meta.get("bbox"):
                    item_out["bbox"] = prev_meta["bbox"]
                rebuilt_items.append(item_out)
                sum_lines += tot_d

            edited_payload["line_items"] = rebuilt_items

            if rebuilt_items:
                declared_ht_str = (edited_payload.get("amount_ht") or {}).get("value")
                try:
                    declared_ht = (
                        Decimal(str(declared_ht_str)) if declared_ht_str else None
                    )
                except InvalidOperation:
                    declared_ht = None

                if declared_ht is not None:
                    diff_ht = abs(sum_lines - declared_ht)
                    if diff_ht <= Decimal("0.05"):
                        st.caption(
                            f"Somme des lignes HT (**{sum_lines:.2f}**) conforme au Total HT (**{declared_ht:.2f}**)."
                        )
                    else:
                        st.warning(
                            f"Somme des lignes HT (**{sum_lines:.2f}**) ≠ Total HT déclaré "
                            f"(**{declared_ht:.2f}**, écart : {diff_ht:.2f})."
                        )

        st.divider()
        if role == "AUDITOR":
            st.info("Profil **AUDITOR** : consultation uniquement.")
        else:
            auto_advance = st.checkbox(
                "Passer automatiquement au prochain dossier après décision",
                value=True,
                key="hitl_auto_advance",
            )
            b_val, b_rej = st.columns(2)
            with b_val:
                approve_clicked = st.button(
                    "Valider le dossier",
                    type="primary",
                    use_container_width=True,
                )
            with b_rej:
                reject_clicked = st.button(
                    "Rejeter le dossier",
                    use_container_width=True,
                )

            if approve_clicked or reject_clicked:
                decision = "VALIDATED" if approve_clicked else "REJECTED"
                corr_type = (
                    selected_doc_type
                    if selected_doc_type != (doc_info.get("doc_type") or "AUTRE")
                    else None
                )
                try:
                    res = client.validate_document(
                        doc_id=doc_id,
                        validated_data=edited_payload,
                        resolved_anomaly_ids=resolved_ids,
                        decision=decision,
                        corrected_doc_type=corr_type,
                    )
                    st.toast(
                        f"Décision {res['status']} enregistrée (Audit {str(res['audit_log_id'])[:8]}…)."
                    )
                    if auto_advance and len(doc_ids) > 1:
                        next_idx = (default_idx + 1) % len(doc_ids)
                        st.session_state["selected_doc_id"] = doc_ids[next_idx]
                    st.rerun()
                except httpx.HTTPStatusError as exc:
                    handle_api_error(exc, context="validation du dossier")
