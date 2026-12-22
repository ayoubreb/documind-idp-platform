"""Point d'entrée Streamlit DocuMind AI : authentification JWT RBAC & console d'accueil."""

import httpx
import streamlit as st
from api_client import API_BASE_URL, DocuMindAPIClient
from ui import (
    apply_theme,
    login_brand_panel,
    module_cards,
    page_header,
    section_title,
    sidebar_profile,
)

st.set_page_config(
    page_title="DocuMind — Conformité Achats",
    page_icon=":clipboard:",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()

if not st.session_state.get("jwt_token"):
    page_header(
        "Accès sécurisé",
        "Espace de contrôle documentaire",
        "Authentification JWT et contrôle d'accès RBAC pour les équipes Achats, Audit et Conformité.",
    )

    left, right = st.columns([1.15, 0.9], gap="large")
    with left:
        login_brand_panel()
    with right:
        st.markdown(
            """
            <div class="dm-login-form-wrap">
              <h2>Connexion</h2>
              <p class="dm-form-hint">Identifiants métier · jeton Bearer · session 60 min</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.form("login_form", clear_on_submit=False):
            email = st.text_input(
                "Adresse e-mail", placeholder="analyste@entreprise.ma"
            )
            password = st.text_input("Mot de passe", type="password")
            submitted = st.form_submit_button(
                "Entrer dans la plateforme", use_container_width=True, type="primary"
            )

        if submitted:
            client = DocuMindAPIClient()
            try:
                token_data = client.login(email=email.strip(), password=password)
                st.session_state["jwt_token"] = token_data["access_token"]
                st.session_state["user_role"] = token_data["role"]
                authed = DocuMindAPIClient(token=token_data["access_token"])
                st.session_state["user_profile"] = authed.get_me()
                st.rerun()
            except httpx.HTTPStatusError as exc:
                st.error(
                    f"Authentification refusée ({exc.response.status_code}). Vérifiez vos identifiants."
                )
            except httpx.RequestError as exc:
                st.error(f"API injoignable ({API_BASE_URL}) : {exc}")
else:
    profile = st.session_state.get("user_profile", {})
    role = st.session_state.get("user_role", "ANALYST")
    display_name = profile.get("full_name") or profile.get("email") or ""

    sidebar_profile()
    page_header(
        "Centre de contrôle",
        f"Bonjour, {display_name}",
        "Sélectionnez un module dans le menu latéral pour déposer, contrôler, piloter ou interroger les dossiers.",
    )

    module_cards(
        [
            {
                "index": "01",
                "title": "Dépôt & Suivi",
                "blurb": "Upload unitaire ou par lot, anti-doublon SHA-256 et file de traitement filtrable.",
            },
            {
                "index": "02",
                "title": "Validation HITL",
                "blurb": "Poste côte à côte : aperçu, bounding boxes, forensique ELA et résolution d'anomalies.",
            },
            {
                "index": "03",
                "title": "KPIs & Audit",
                "blurb": "Taux STP, latence, journal immuable et exports réglementaires CSV/JSON.",
            },
            {
                "index": "04",
                "title": "Fournisseurs 360°",
                "blurb": "KYC, RIB, attestations, consommation PO et scoring de risque tiers.",
            },
            {
                "index": "05",
                "title": "Active Learning",
                "blurb": "Ré-entraînement à chaud, mémoire few-shot et calibration Conformal du seuil STP.",
            },
            {
                "index": "06",
                "title": "Assistant RAG",
                "blurb": "Recherche hybride SQL + pgvector avec citations vérifiées vers le poste HITL.",
            },
        ]
    )

    client = DocuMindAPIClient()
    try:
        pos = client.list_purchase_orders()
        section_title("Référentiel bons de commande", f"{len(pos)} PO actifs")
        with st.expander("Afficher le référentiel PO", expanded=False):
            st.dataframe(pos, use_container_width=True, hide_index=True)
    except Exception:
        pass

    if role == "ADMIN":
        section_title("Administration", "Réservé ADMIN")
        new_thresh = st.slider(
            "Seuil de décision automatique STP (S_global)",
            min_value=0.50,
            max_value=0.99,
            value=0.85,
            step=0.01,
        )
        if st.button("Mettre à jour le seuil STP", type="primary"):
            res = client.update_stp_threshold(new_thresh)
            st.success(f"Seuil STP mis à jour à {res['stp_threshold']:.2f}.")
