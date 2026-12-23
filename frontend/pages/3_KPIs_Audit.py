"""Page 3 : Dashboard KPIs, journal d'audit immuable & exports CSV/JSON."""

import json
from typing import Any, Optional

import pandas as pd
import plotly.express as px
import streamlit as st
from api_client import (
    DocuMindAPIClient,
    handle_api_error,
    require_authenticated_client,
)
from ui import (
    PLOTLY_COLORS,
    empty_state,
    kpi_strip,
    page_header,
    section_title,
    sidebar_profile,
    style_plotly,
)

st.set_page_config(
    page_title="KPIs & Audit — DocuMind",
    page_icon=":bar_chart:",
    layout="wide",
)
client = require_authenticated_client()

sidebar_profile()
page_header(
    "Pilotage",
    "KPIs et journal d'audit",
    "Mesurez l'automatisation STP, la latence IA, les anomalies récurrentes et la traçabilité immuable.",
)


@st.cache_data(ttl=25, show_spinner=False)
def _cached_export(base_url: str, token: str, fmt: str, status: Optional[str]) -> bytes:
    api = DocuMindAPIClient(base_url=base_url, token=token)
    return api.export_documents(fmt, status=status)


def _compute_state_diff(before: Any, after: Any) -> list[dict[str, str]]:
    """Construit une table lisible des clés modifiées entre before_state et after_state."""
    b_dict = before if isinstance(before, dict) else {}
    a_dict = after if isinstance(after, dict) else {}
    all_keys = sorted(set(b_dict.keys()) | set(a_dict.keys()))
    changes: list[dict[str, str]] = []
    for key in all_keys:
        b_val = b_dict.get(key)
        a_val = a_dict.get(key)
        if b_val != a_val:
            changes.append(
                {
                    "Champ": str(key),
                    "Avant": json.dumps(b_val, ensure_ascii=False)[:180],
                    "Après": json.dumps(a_val, ensure_ascii=False)[:180],
                }
            )
    return changes


d_col1, d_col2, d_col3 = st.columns([1.2, 1, 1])
with d_col1:
    use_dates = st.checkbox("Filtrer sur une plage de dates", value=False)
with d_col2:
    from_d = st.date_input("Date début") if use_dates else None
with d_col3:
    to_d = st.date_input("Date fin") if use_dates else None

try:
    kpis = client.get_kpis(
        from_date=from_d.isoformat() if from_d else None,
        to_date=to_d.isoformat() if to_d else None,
    )
except Exception as exc:
    handle_api_error(exc, context="chargement des KPIs")
    st.stop()

stp_rate = float(kpis.get("stp_rate", 0.0) or 0.0)
avg_lat = float(kpis.get("avg_latency_ms", 0.0) or 0.0)
acc_hitl = float(kpis.get("accuracy_pre_post_hitl", 0.0) or 0.0)
proc_docs = int(kpis.get("processed_documents", 0) or 0)
tot_docs = int(kpis.get("total_documents", 0) or 0)

kpi_strip(
    [
        {
            "label": "Taux STP",
            "value": f"{stp_rate:.1f} %",
            "sub": "Cible SLA : 65 % – 75 %",
            "tone": "ok" if stp_rate >= 65.0 else "warn",
        },
        {
            "label": "Latence moyenne IA",
            "value": f"{avg_lat:.0f} ms",
            "sub": "Cible P50 < 5 000 ms",
            "tone": "ok" if avg_lat <= 5000.0 else "warn",
        },
        {
            "label": "Volume traité",
            "value": f"{proc_docs} / {tot_docs}",
            "sub": "Documents passés par le pipeline",
            "tone": "neutral",
        },
        {
            "label": "Exactitude pré/post HITL",
            "value": f"{acc_hitl:.1f} %",
            "sub": "Stabilité extraction IA vs humain",
            "tone": "ok" if acc_hitl >= 85.0 else "warn",
        },
    ]
)

section_title("Répartitions", "Volumes & anomalies")
g_col1, g_col2 = st.columns(2)
with g_col1:
    st.markdown("##### Classes documentaires")
    dt_map = kpis.get("doc_type_breakdown", {})
    if dt_map:
        df_dt = pd.DataFrame([{"Classe": k, "Volume": v} for k, v in dt_map.items()])
        fig_dt = px.pie(
            df_dt,
            names="Classe",
            values="Volume",
            hole=0.48,
            color_discrete_sequence=PLOTLY_COLORS,
        )
        style_plotly(fig_dt, height=320)
        st.plotly_chart(fig_dt, use_container_width=True)
    else:
        st.info("Aucune donnée de classification disponible.")

with g_col2:
    st.markdown("##### Anomalies par règle")
    anom_map = kpis.get("anomaly_breakdown", {})
    if anom_map:
        df_anom = pd.DataFrame(
            [{"Règle": k, "Occurrences": v} for k, v in anom_map.items()]
        ).sort_values("Occurrences", ascending=False)
        fig_anom = px.bar(
            df_anom,
            x="Règle",
            y="Occurrences",
            color="Règle",
            color_discrete_sequence=PLOTLY_COLORS,
        )
        style_plotly(fig_anom, height=320)
        fig_anom.update_layout(showlegend=False)
        st.plotly_chart(fig_anom, use_container_width=True)
    else:
        st.info("Aucune anomalie enregistrée sur la période.")

section_title("Exports réglementaires", "ERP / comptabilité")
ex_col1, ex_col2, ex_col3 = st.columns([1.4, 1, 1])
with ex_col1:
    export_status = st.selectbox(
        "Filtrer le statut à exporter",
        ["TOUS", "VALIDATED", "AUTO_VALIDATED", "NEEDS_REVIEW", "REJECTED"],
    )
status_param = None if export_status == "TOUS" else export_status
token_str = str(st.session_state.get("jwt_token") or "")

with ex_col2:
    st.write("")
    st.write("")
    try:
        csv_bytes = _cached_export(client.base_url, token_str, "csv", status_param)
        st.download_button(
            "Télécharger CSV",
            data=csv_bytes,
            file_name=f"documind_export_{(status_param or 'all').lower()}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    except Exception as exc:
        handle_api_error(exc, context="export CSV")

with ex_col3:
    st.write("")
    st.write("")
    try:
        json_bytes = _cached_export(client.base_url, token_str, "json", status_param)
        st.download_button(
            "Télécharger JSON",
            data=json_bytes,
            file_name=f"documind_export_{(status_param or 'all').lower()}.json",
            mime="application/json",
            use_container_width=True,
        )
    except Exception as exc:
        handle_api_error(exc, context="export JSON")

section_title("Journal d'audit immuable", "Snapshots before / after")
try:
    logs = client.get_audit_logs(limit=150)
except Exception as exc:
    handle_api_error(exc, context="chargement du journal d'audit")
    logs = []

if not logs:
    empty_state(
        "Journal d'audit vide",
        "Les validations HITL, rejets et actions critiques seront enregistrés ici automatiquement.",
    )
else:
    af1, af2 = st.columns([1.2, 2])
    with af1:
        actions = sorted(
            {str(lg.get("action") or "") for lg in logs if lg.get("action")}
        )
        action_filter = st.selectbox("Filtrer par action", ["TOUTES", *actions])
    with af2:
        audit_search = st.text_input(
            "Rechercher opérateur ou Document ID",
            placeholder="Ex. analyst@documind.ai ou ID dossier",
        )

    filtered_logs = [
        lg
        for lg in logs
        if (action_filter == "TOUTES" or lg.get("action") == action_filter)
        and (
            not audit_search.strip()
            or audit_search.strip().lower()
            in f"{lg.get('user_email') or ''} {lg.get('user_id') or ''} {lg.get('document_id') or ''}".lower()
        )
    ]

    summary_rows = [
        {
            "Horodatage": str(lg["timestamp"])[:19].replace("T", " "),
            "Action": lg["action"],
            "Opérateur": lg.get("user_email") or lg["user_id"],
            "Document ID": lg["document_id"],
        }
        for lg in filtered_logs
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    if filtered_logs:
        with st.expander(
            "Inspecter le différentiel JSONB (before_state vs after_state)",
            expanded=True,
        ):
            log_options = {
                f"#{idx} · {str(lg['timestamp'])[:19].replace('T', ' ')} · {lg['action']} · {str(lg['document_id'])[:8]}…": idx
                for idx, lg in enumerate(filtered_logs)
            }
            sel_l, sel_r = st.columns([3, 1])
            with sel_l:
                chosen_key = st.selectbox(
                    "Événement à inspecter", list(log_options.keys())
                )
            chosen_log = filtered_logs[log_options[chosen_key]]
            with sel_r:
                st.write("")
                st.write("")
                if chosen_log.get("document_id") and st.button(
                    "Ouvrir le dossier en HITL →",
                    use_container_width=True,
                    type="primary",
                ):
                    st.session_state["selected_doc_id"] = str(chosen_log["document_id"])
                    st.switch_page("pages/2_Validation_HITL.py")

            diff_rows = _compute_state_diff(
                chosen_log.get("before_state"), chosen_log.get("after_state")
            )
            if diff_rows:
                st.markdown("##### Synthèse des champs modifiés")
                st.dataframe(
                    pd.DataFrame(diff_rows), use_container_width=True, hide_index=True
                )

            b_col, a_col = st.columns(2)
            with b_col:
                st.markdown("**État avant (JSONB)**")
                st.code(
                    json.dumps(
                        chosen_log.get("before_state"), indent=2, ensure_ascii=False
                    ),
                    language="json",
                )
            with a_col:
                st.markdown("**État après (JSONB)**")
                st.code(
                    json.dumps(
                        chosen_log.get("after_state"), indent=2, ensure_ascii=False
                    ),
                    language="json",
                )
