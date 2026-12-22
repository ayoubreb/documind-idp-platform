"""Page 3 : Dashboard KPIs, journal d'audit immuable & exports CSV/JSON."""

import json

import pandas as pd
import plotly.express as px
import streamlit as st
from api_client import require_authenticated_client
from ui import PLOTLY_COLORS, page_header, section_title, sidebar_profile, style_plotly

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
    "Mesurez l'automatisation, les risques, les performances et les décisions traçables.",
)

d_col1, d_col2, d_col3 = st.columns([1, 1, 2])
with d_col1:
    use_dates = st.checkbox("Filtrer sur une plage de dates", value=False)
with d_col2:
    from_d = st.date_input("Date début") if use_dates else None
with d_col3:
    to_d = st.date_input("Date fin") if use_dates else None

kpis = client.get_kpis(
    from_date=from_d.isoformat() if from_d else None,
    to_date=to_d.isoformat() if to_d else None,
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Taux STP", f"{kpis['stp_rate']:.1f} %", help="Cible SLA : 65 % – 75 %")
c2.metric(
    "Latence moyenne IA", f"{kpis['avg_latency_ms']:.0f} ms", help="Cible P50 < 5000 ms"
)
c3.metric("Volume traité", f"{kpis['processed_documents']} / {kpis['total_documents']}")
c4.metric("Exactitude pré/post HITL", f"{kpis['accuracy_pre_post_hitl']:.1f} %")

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
            hole=0.45,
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
        )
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
ex_col1, ex_col2, ex_col3 = st.columns(3)
with ex_col1:
    export_status = st.selectbox(
        "Filtrer le statut à exporter",
        ["TOUS", "VALIDATED", "AUTO_VALIDATED", "NEEDS_REVIEW", "REJECTED"],
    )
status_param = None if export_status == "TOUS" else export_status
with ex_col2:
    csv_bytes = client.export_documents("csv", status=status_param)
    st.download_button(
        "Télécharger CSV",
        data=csv_bytes,
        file_name="documind_export.csv",
        mime="text/csv",
        use_container_width=True,
    )
with ex_col3:
    json_bytes = client.export_documents("json", status=status_param)
    st.download_button(
        "Télécharger JSON",
        data=json_bytes,
        file_name="documind_export.json",
        mime="application/json",
        use_container_width=True,
    )

section_title("Journal d'audit", "Snapshots before / after")
logs = client.get_audit_logs(limit=100)
if not logs:
    st.info("Aucune entrée dans le journal d'audit pour le moment.")
else:
    summary_rows = [
        {
            "Horodatage": lg["timestamp"],
            "Action": lg["action"],
            "Opérateur": lg.get("user_email") or lg["user_id"],
            "Document ID": lg["document_id"],
        }
        for lg in logs
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    with st.expander("Inspecter le différentiel JSONB (before_state vs after_state)"):
        selected_idx = st.number_input(
            "Indice de l'événement (0 = plus récent)",
            min_value=0,
            max_value=len(logs) - 1,
            value=0,
        )
        chosen_log = logs[int(selected_idx)]
        b_col, a_col = st.columns(2)
        with b_col:
            st.markdown("**État avant**")
            st.code(
                json.dumps(
                    chosen_log.get("before_state"), indent=2, ensure_ascii=False
                ),
                language="json",
            )
        with a_col:
            st.markdown("**État après**")
            st.code(
                json.dumps(chosen_log.get("after_state"), indent=2, ensure_ascii=False),
                language="json",
            )
