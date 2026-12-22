"""Page 4 : Dossier Fournisseur 360°."""

import pandas as pd
import plotly.express as px
import streamlit as st
from api_client import require_authenticated_client
from ui import PLOTLY_COLORS, page_header, section_title, sidebar_profile, style_plotly

st.set_page_config(
    page_title="Fournisseurs 360° — DocuMind",
    page_icon=":office:",
    layout="wide",
)
client = require_authenticated_client()

sidebar_profile()
page_header(
    "Tier & KYC",
    "Dossier fournisseur 360°",
    "Identité fiscale, pièces bancaires, attestations et consommation budgétaire PO.",
)

suppliers = client.list_suppliers()
if not suppliers:
    st.info("Aucun fournisseur référencé pour le moment.")
    st.stop()

n_total = len(suppliers)
n_complete = sum(1 for s in suppliers if s["completeness_score"] >= 100.0)
n_high_risk = sum(1 for s in suppliers if s["risk_tier"] == "HIGH")
avg_comp = sum(float(s["completeness_score"]) for s in suppliers) / max(1, n_total)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Fournisseurs résolus", str(n_total))
k2.metric("KYC complets", f"{n_complete} / {n_total}")
k3.metric("Risque élevé", str(n_high_risk))
k4.metric("Complétude moyenne", f"{avg_comp:.1f} %")

section_title("Référentiel consolidé", "Entity resolution")
df_sup = pd.DataFrame(
    [
        {
            "Fournisseur": s["canonical_name"],
            "ICE / SIRET": s["tax_id"] or "Non renseigné",
            "Risque": s["risk_tier"],
            "Complétude (%)": s["completeness_score"],
            "PO actif": "Oui" if s["has_active_po"] else "Non",
            "RIB validé": "Oui" if s["has_validated_rib"] else "Non",
            "Attestation": (
                "Valide"
                if s["has_valid_attestation"]
                else ("Expirée" if s["has_expired_attestation"] else "Absente")
            ),
            "Engagé PO (TTC)": s["po_total_committed_ttc"],
            "Facturé (TTC)": s["invoiced_total_ttc"],
            "Conso. PO (%)": s["po_budget_utilization_pct"],
            "Anomalies ouvertes": s["open_anomalies_count"],
            "Score fraude ML": round(float(s["avg_fraud_risk_score"]) * 100.0, 1),
        }
        for s in suppliers
    ]
)
st.dataframe(df_sup, use_container_width=True, hide_index=True)

sup_options = {
    f"{s['canonical_name']} ({s['tax_id'] or s['supplier_key']}) — "
    f"Risque {s['risk_tier']} · KYC {s['completeness_score']:.0f}%": s["supplier_key"]
    for s in suppliers
}
keys_list = list(sup_options.values())
default_key = st.session_state.get("selected_supplier_key", keys_list[0])
default_idx = keys_list.index(default_key) if default_key in keys_list else 0

chosen_sup_label = st.selectbox(
    "Inspecter une fiche 360°",
    list(sup_options.keys()),
    index=default_idx,
)
selected_key = sup_options[chosen_sup_label]
st.session_state["selected_supplier_key"] = selected_key

dossier = client.get_supplier_dossier(selected_key)

section_title("Fiche détaillée", dossier["canonical_name"])
d_left, d_right = st.columns([1.1, 1], gap="large")
with d_left:
    st.markdown(
        f"- **Identifiant fiscal (ICE / SIRET)** : `{dossier['tax_id'] or 'Manquant'}`\n"
        f"- **Variantes résolues** : {', '.join(f'`{a}`' for a in dossier['name_aliases'])}\n"
        f"- **IBAN de référence** : "
        + (
            ", ".join(f"`{ib}`" for ib in dossier["validated_ibans"])
            if dossier["validated_ibans"]
            else "*Aucun RIB validé*"
        )
        + "\n"
        f"- **Expiration attestation** : "
        f"`{dossier['latest_attestation_expiry'] or 'Aucune attestation déposée'}`"
    )

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("ID fiscal", "Conforme" if dossier["tax_id"] else "Absent")
    p2.metric("Commande PO", "Actif" if dossier["has_active_po"] else "Absent")
    p3.metric("RIB référent", "Validé" if dossier["has_validated_rib"] else "Absent")
    p4.metric(
        "Attestation",
        (
            "Valide"
            if dossier["has_valid_attestation"]
            else ("Expirée" if dossier["has_expired_attestation"] else "Absente")
        ),
    )

with d_right:
    st.markdown("##### Budget PO vs facturé")
    df_budget = pd.DataFrame(
        [
            {
                "Poste": "Budget PO engagé (TTC)",
                "Montant": dossier["po_total_committed_ttc"],
            },
            {"Poste": "Total facturé (TTC)", "Montant": dossier["invoiced_total_ttc"]},
        ]
    )
    fig_b = px.bar(
        df_budget,
        x="Poste",
        y="Montant",
        color="Poste",
        text_auto=".2f",
        color_discrete_sequence=PLOTLY_COLORS[:2],
    )
    style_plotly(fig_b, height=270)
    fig_b.update_layout(showlegend=False)
    st.plotly_chart(fig_b, use_container_width=True)
    if dossier["po_budget_utilization_pct"] > 102.0:
        st.error(
            f"Dépassement budgétaire cumulé : "
            f"{dossier['po_budget_utilization_pct']:.1f} % du plafond PO actif."
        )

docs_list = dossier.get("documents") or []
section_title("Pièces rattachées", f"{len(docs_list)} document(s)")
if not docs_list:
    st.info(
        "Aucun document soumis pour ce fournisseur (seul le PO référentiel existe)."
    )
else:
    st.dataframe(pd.DataFrame(docs_list), use_container_width=True, hide_index=True)
    doc_jump_map = {
        f"[{d['doc_type']}] {d['filename']} — {d['status']} "
        f"(Fraude ML: {(d['fraud_risk_score'] or 0) * 100:.1f}%)": d["document_id"]
        for d in docs_list
    }
    j_col1, j_col2 = st.columns([3, 1])
    with j_col1:
        jump_label = st.selectbox(
            "Ouvrir une pièce dans le poste HITL", list(doc_jump_map.keys())
        )
    with j_col2:
        st.write("")
        st.write("")
        if st.button("Ouvrir en HITL", use_container_width=True, type="primary"):
            st.session_state["selected_doc_id"] = doc_jump_map[jump_label]
            st.switch_page("pages/2_Validation_HITL.py")
