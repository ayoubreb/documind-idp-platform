"""Point d'entrée Streamlit DocuMind AI : authentification JWT RBAC & console d'accueil."""

import html

import httpx
import pandas as pd
import streamlit as st
from api_client import API_BASE_URL, DocuMindAPIClient, handle_api_error
from ui import (
    apply_theme,
    kpi_strip,
    login_brand_panel,
    module_cards,
    page_header,
    section_title,
    sidebar_profile,
    status_chip,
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

    health = DocuMindAPIClient().check_health()
    api_status = str(health.get("status", "DOWN")).upper()
    model_version = str(health.get("model_version") or "").strip()

    left, right = st.columns([1.12, 0.98], gap="large")
    with left:
        login_brand_panel()
    with right:
        if api_status == "UP":
            health_chip = status_chip("API en ligne", "ok")
            meta_html = (
                f"Modèle actif : <code>{html.escape(model_version)}</code>"
                if model_version
                else "Service prêt à authentifier."
            )
        elif api_status == "DEGRADED":
            health_chip = status_chip("API dégradée", "warn")
            meta_html = "API accessible mais classifieur indisponible."
        else:
            health_chip = status_chip("API hors ligne", "danger")
            meta_html = f"Endpoint : <code>{html.escape(API_BASE_URL)}</code>"

        with st.form("login_form", clear_on_submit=False):
            st.markdown(
                (
                    '<div class="dm-login-form-wrap">'
                    '<div class="dm-login-header">'
                    "<h2>Connexion</h2>"
                    f"{health_chip}"
                    "</div>"
                    '<p class="dm-form-hint">Identifiants métier · jeton Bearer · session 60 min</p>'
                    f'<div class="dm-login-meta">{meta_html}</div>'
                    "</div>"
                ),
                unsafe_allow_html=True,
            )
            email = st.text_input("Adresse e-mail", placeholder="admin@documind.ai")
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
                if exc.response.status_code == 429:
                    st.warning(
                        "Trop de tentatives de connexion. Patientez quelques secondes avant de réessayer."
                    )
                else:
                    st.error(
                        f"Authentification refusée ({exc.response.status_code}). Vérifiez vos identifiants."
                    )
            except httpx.RequestError as exc:
                st.error(f"API injoignable ({API_BASE_URL}) : {exc}")

        with st.expander(
            "Comptes RBAC de démonstration (environnement local)", expanded=False
        ):
            st.markdown(
                "- **ADMIN** : `admin@documind.ai` — accès complet & MLOps\n"
                "- **ANALYST** : `analyst@documind.ai` — dépôt, validation HITL & RAG\n"
                "- **AUDITOR** : `auditor@documind.ai` — lecture, KPIs, audit & RAG"
            )
else:
    profile = st.session_state.get("user_profile", {})
    role = st.session_state.get("user_role", "ANALYST")
    display_name = profile.get("full_name") or profile.get("email") or ""

    sidebar_profile()
    page_header(
        "Centre de contrôle",
        f"Bonjour, {display_name}",
        "Pilotez l'ingestion documentaire, les contrôles de conformité HITL, la surveillance anti-fraude et l'audit RAG.",
    )

    client = DocuMindAPIClient()
    pending_review_count = 0
    total_docs = 0
    stp_rate = 0.0
    avg_latency_ms = 0.0
    current_stp_thresh = 0.85

    try:
        kpis = client.get_kpis()
        total_docs = int(kpis.get("total_documents", 0) or 0)
        stp_rate = float(kpis.get("stp_rate", 0.0) or 0.0)
        avg_latency_ms = float(kpis.get("avg_latency_ms", 0.0) or 0.0)
        pending_listing = client.list_documents(status="NEEDS_REVIEW", limit=1)
        pending_review_count = int(pending_listing.get("total", 0) or 0)
    except Exception as exc:
        handle_api_error(exc, context="chargement des indicateurs d'accueil")

    kpi_strip(
        [
            {
                "label": "Documents suivis",
                "value": str(total_docs),
                "sub": "Toutes classes confondues",
                "tone": "neutral",
            },
            {
                "label": "File HITL en attente",
                "value": str(pending_review_count),
                "sub": (
                    "Action analyste requise"
                    if pending_review_count > 0
                    else "File à jour"
                ),
                "tone": "warn" if pending_review_count > 0 else "ok",
            },
            {
                "label": "Taux d'automatisation STP",
                "value": f"{stp_rate:.1f} %",
                "sub": "Cible SLA : 65 % – 75 %",
                "tone": "ok" if stp_rate >= 65.0 else "warn",
            },
            {
                "label": "Latence moyenne IA",
                "value": f"{avg_latency_ms:.0f} ms",
                "sub": "Cible P50 < 5 000 ms",
                "tone": "ok" if avg_latency_ms <= 5000.0 else "warn",
            },
        ]
    )

    section_title("Modules de la plateforme", "Navigation directe")
    module_cards(
        [
            {
                "index": "01",
                "title": "Dépôt & Suivi",
                "blurb": "Upload unitaire ou par lot, découpage de liasses PDF, anti-doublon SHA-256 et suivi temps réel.",
                "badge": "Lecture seule" if role == "AUDITOR" else "Ingestion",
                "badge_kind": "neutral" if role == "AUDITOR" else "info",
                "page": "pages/1_Depot_Suivi.py",
                "cta": "Ouvrir Dépôt & Suivi →",
            },
            {
                "index": "02",
                "title": "Validation HITL",
                "blurb": "Poste côte à côte : aperçu annoté, bounding boxes, forensique ELA, SHAP et résolution d'anomalies.",
                "badge": (
                    f"{pending_review_count} à réviser"
                    if pending_review_count > 0
                    else "À jour"
                ),
                "badge_kind": "warn" if pending_review_count > 0 else "ok",
                "page": "pages/2_Validation_HITL.py",
                "cta": "Ouvrir Validation HITL →",
            },
            {
                "index": "03",
                "title": "KPIs & Audit",
                "blurb": "Taux STP, latence IA, journal immuable before/after et exports réglementaires CSV/JSON.",
                "badge": "Pilotage",
                "badge_kind": "info",
                "page": "pages/3_KPIs_Audit.py",
                "cta": "Ouvrir KPIs & Audit →",
            },
            {
                "index": "04",
                "title": "Fournisseurs 360°",
                "blurb": "Résolution d'entités, KYC, RIB validés, attestations, consommation PO et scoring risque tiers.",
                "badge": "KYC & Risque",
                "badge_kind": "info",
                "page": "pages/4_Fournisseurs_360.py",
                "cta": "Ouvrir Fournisseurs 360° →",
            },
            {
                "index": "05",
                "title": "Active Learning",
                "blurb": "Ré-entraînement à chaud, mémoire few-shot, calibration Conformal STP et testeur d'inférence.",
                "badge": "MLOps",
                "badge_kind": "info",
                "page": "pages/5_Active_Learning_MLOps.py",
                "cta": "Ouvrir Active Learning →",
            },
            {
                "index": "06",
                "title": "Assistant RAG",
                "blurb": "Recherche hybride SQL + pgvector sur les textes OCR avec citations vérifiées vers le poste HITL.",
                "badge": "Hybride SQL+Vec",
                "badge_kind": "ok",
                "page": "pages/6_Assistant_RAG_Audit.py",
                "cta": "Ouvrir Assistant RAG →",
            },
        ]
    )

    try:
        pos = client.list_purchase_orders()
        section_title("Référentiel bons de commande", f"{len(pos)} PO actifs")
        with st.expander("Afficher le référentiel PO", expanded=False):
            if pos:
                st.dataframe(
                    pd.DataFrame(pos),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "po_number": st.column_config.TextColumn("N° PO"),
                        "vendor_name": st.column_config.TextColumn("Fournisseur"),
                        "vendor_tax_id": st.column_config.TextColumn("ICE / SIRET"),
                        "expected_amount_ttc": st.column_config.NumberColumn(
                            "Montant TTC", format="%.2f"
                        ),
                        "currency": st.column_config.TextColumn("Devise"),
                        "status": st.column_config.TextColumn("Statut"),
                    },
                )
            else:
                st.info("Aucun bon de commande référencé.")
    except Exception:
        pass

    if role == "ADMIN":
        try:
            mlops_info = client.get_mlops_status()
            current_stp_thresh = float(
                mlops_info.get("current_stp_threshold", 0.85) or 0.85
            )
        except Exception:
            current_stp_thresh = 0.85

        section_title("Administration STP", "Réservé ADMIN")
        adm_c1, adm_c2 = st.columns([2.2, 1], gap="medium")
        with adm_c1:
            new_thresh = st.slider(
                "Seuil de décision automatique STP (S_global)",
                min_value=0.50,
                max_value=0.99,
                value=min(0.99, max(0.50, current_stp_thresh)),
                step=0.01,
            )
        with adm_c2:
            st.write("")
            st.write("")
            if st.button(
                "Mettre à jour le seuil STP",
                type="primary",
                use_container_width=True,
            ):
                try:
                    res = client.update_stp_threshold(new_thresh)
                    st.success(f"Seuil STP mis à jour à {res['stp_threshold']:.2f}.")
                except Exception as exc:
                    handle_api_error(exc, context="mise à jour du seuil STP")
