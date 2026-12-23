"""Page 4 : Dossier Fournisseur 360°."""

import pandas as pd
import plotly.express as px
import streamlit as st
from api_client import handle_api_error, require_authenticated_client
from ui import (
    PLOTLY_COLORS,
    empty_state,
    kpi_strip,
    page_header,
    section_title,
    semantic_status_chip,
    sidebar_profile,
    status_chip,
    style_plotly,
)

st.set_page_config(
    page_title="Fournisseurs 360° — DocuMind",
    page_icon=":office:",
    layout="wide",
)
client = require_authenticated_client()

sidebar_profile()
page_header(
    "Tiers & KYC",
    "Dossier fournisseur 360°",
    "Identité fiscale, pièces bancaires, attestations réglementaires et consommation budgétaire PO.",
)

try:
    suppliers = client.list_suppliers()
except Exception as exc:
    handle_api_error(exc, context="chargement du référentiel fournisseurs")
    st.stop()

if not suppliers:
    empty_state(
        "Aucun fournisseur référencé",
        "Déposez et analysez un premier document fournisseur pour initialiser la vue 360°.",
        cta_label="Aller dans Dépôt & Suivi →",
        target_page="pages/1_Depot_Suivi.py",
    )
    st.stop()

n_total = len(suppliers)
n_complete = sum(1 for s in suppliers if float(s["completeness_score"]) >= 100.0)
n_high_risk = sum(1 for s in suppliers if s["risk_tier"] == "HIGH")
avg_comp = sum(float(s["completeness_score"]) for s in suppliers) / max(1, n_total)

kpi_strip(
    [
        {
            "label": "Fournisseurs résolus",
            "value": str(n_total),
            "sub": "Entity resolution ICE / nom",
            "tone": "neutral",
        },
        {
            "label": "Dossiers KYC complets",
            "value": f"{n_complete} / {n_total}",
            "sub": "ID fiscal · PO · RIB · Attestation",
            "tone": "ok" if n_complete == n_total else "warn",
        },
        {
            "label": "Risque tiers élevé",
            "value": str(n_high_risk),
            "sub": "Scoring ML + anomalies ouvertes",
            "tone": "danger" if n_high_risk > 0 else "ok",
        },
        {
            "label": "Complétude moyenne",
            "value": f"{avg_comp:.1f} %",
            "sub": "Taux de conformité documentaire",
            "tone": "ok" if avg_comp >= 75.0 else "warn",
        },
    ]
)

section_title("Référentiel consolidé", "Filtres KYC & risque")
sf1, sf2, sf3 = st.columns([2, 1, 1])
with sf1:
    sup_search = st.text_input(
        "Rechercher fournisseur ou ICE / SIRET",
        placeholder="Ex. ATLAS LOGISTIQUE ou 001548792000045",
    )
with sf2:
    risk_filter = st.selectbox("Niveau de risque", ["TOUS", "HIGH", "MEDIUM", "LOW"])
with sf3:
    kyc_filter = st.selectbox(
        "Statut KYC", ["TOUS", "Complet (100 %)", "Incomplet (< 100 %)"]
    )

filtered_suppliers = [
    s
    for s in suppliers
    if (risk_filter == "TOUS" or s["risk_tier"] == risk_filter)
    and (
        kyc_filter == "TOUS"
        or (kyc_filter == "Complet (100 %)" and float(s["completeness_score"]) >= 100.0)
        or (
            kyc_filter == "Incomplet (< 100 %)"
            and float(s["completeness_score"]) < 100.0
        )
    )
    and (
        not sup_search.strip()
        or sup_search.strip().lower()
        in f"{s['canonical_name']} {s.get('tax_id') or ''} {s['supplier_key']}".lower()
    )
]

if not filtered_suppliers:
    st.info("Aucun fournisseur ne correspond aux filtres sélectionnés.")
    st.stop()

df_sup = pd.DataFrame(
    [
        {
            "Fournisseur": s["canonical_name"],
            "ICE / SIRET": s["tax_id"] or "Non renseigné",
            "Risque": s["risk_tier"],
            "Complétude (%)": float(s["completeness_score"]),
            "PO actif": "Oui" if s["has_active_po"] else "Non",
            "RIB validé": "Oui" if s["has_validated_rib"] else "Non",
            "Attestation": (
                "Valide"
                if s["has_valid_attestation"]
                else ("Expirée" if s["has_expired_attestation"] else "Absente")
            ),
            "Engagé PO (TTC)": float(s["po_total_committed_ttc"]),
            "Facturé (TTC)": float(s["invoiced_total_ttc"]),
            "Conso. PO (%)": min(150.0, float(s["po_budget_utilization_pct"])),
            "Anomalies ouvertes": int(s["open_anomalies_count"]),
            "Fraude ML (%)": round(float(s["avg_fraud_risk_score"]) * 100.0, 1),
        }
        for s in filtered_suppliers
    ]
)
st.dataframe(
    df_sup,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Complétude (%)": st.column_config.ProgressColumn(
            "Complétude KYC", min_value=0.0, max_value=100.0, format="%.0f %%"
        ),
        "Conso. PO (%)": st.column_config.ProgressColumn(
            "Conso. PO", min_value=0.0, max_value=120.0, format="%.1f %%"
        ),
        "Engagé PO (TTC)": st.column_config.NumberColumn(format="%.2f"),
        "Facturé (TTC)": st.column_config.NumberColumn(format="%.2f"),
        "Fraude ML (%)": st.column_config.NumberColumn(format="%.1f %%"),
    },
)

sup_options = {
    f"{s['canonical_name']} ({s['tax_id'] or s['supplier_key']}) — "
    f"Risque {s['risk_tier']} · KYC {float(s['completeness_score']):.0f}%": s[
        "supplier_key"
    ]
    for s in filtered_suppliers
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

try:
    dossier = client.get_supplier_dossier(selected_key)
except Exception as exc:
    handle_api_error(exc, context="chargement du dossier fournisseur 360°")
    st.stop()

section_title("Fiche détaillée 360°", dossier["canonical_name"])

kyc_chips = " ".join(
    [
        semantic_status_chip(dossier.get("risk_tier")),
        status_chip(
            "ID fiscal conforme" if dossier.get("tax_id") else "ID fiscal absent",
            "ok" if dossier.get("tax_id") else "warn",
        ),
        status_chip(
            "PO actif" if dossier.get("has_active_po") else "Aucun PO actif",
            "ok" if dossier.get("has_active_po") else "neutral",
        ),
        status_chip(
            "RIB validé" if dossier.get("has_validated_rib") else "RIB non validé",
            "ok" if dossier.get("has_validated_rib") else "warn",
        ),
        status_chip(
            (
                "Attestation valide"
                if dossier.get("has_valid_attestation")
                else (
                    "Attestation expirée"
                    if dossier.get("has_expired_attestation")
                    else "Attestation absente"
                )
            ),
            (
                "ok"
                if dossier.get("has_valid_attestation")
                else ("danger" if dossier.get("has_expired_attestation") else "warn")
            ),
        ),
    ]
)
st.markdown(
    f'<div style="display:flex;flex-wrap:wrap;gap:.45rem;margin-bottom:.9rem;">{kyc_chips}</div>',
    unsafe_allow_html=True,
)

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
        f"`{dossier['latest_attestation_expiry'] or 'Aucune attestation déposée'}`\n"
        f"- **Score complétude KYC** : **{float(dossier['completeness_score']):.0f} %** · "
        f"**Score fraude ML moyen** : **{float(dossier['avg_fraud_risk_score']) * 100:.1f} %**"
    )

with d_right:
    st.markdown("##### Budget PO vs facturé")
    df_budget = pd.DataFrame(
        [
            {
                "Poste": "Budget PO engagé (TTC)",
                "Montant": float(dossier["po_total_committed_ttc"]),
            },
            {
                "Poste": "Total facturé (TTC)",
                "Montant": float(dossier["invoiced_total_ttc"]),
            },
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
    style_plotly(fig_b, height=265)
    fig_b.update_layout(showlegend=False)
    st.plotly_chart(fig_b, use_container_width=True)
    if float(dossier["po_budget_utilization_pct"]) > 102.0:
        st.error(
            f"Dépassement budgétaire cumulé : "
            f"{float(dossier['po_budget_utilization_pct']):.1f} % du plafond PO actif."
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
        f"(Fraude ML: {float(d.get('fraud_risk_score') or 0) * 100:.1f}%)": d[
            "document_id"
        ]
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
        if st.button("Ouvrir en HITL →", use_container_width=True, type="primary"):
            st.session_state["selected_doc_id"] = doc_jump_map[jump_label]
            st.switch_page("pages/2_Validation_HITL.py")
