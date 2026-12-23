"""Page 5 : Active Learning HITL, registre de modèles, monitoring drift & testeur d'inférence."""

import time

import pandas as pd
import plotly.express as px
import streamlit as st
from api_client import handle_api_error, require_authenticated_client
from ui import (
    confidence_bar,
    kpi_strip,
    page_header,
    section_title,
    semantic_status_chip,
    sidebar_profile,
    status_chip,
    style_plotly,
)

st.set_page_config(
    page_title="Active Learning — DocuMind",
    page_icon=":brain:",
    layout="wide",
)
client = require_authenticated_client()
role = st.session_state.get("user_role", "ANALYST")

sidebar_profile()
page_header(
    "MLOps",
    "Active Learning & calibration",
    "Pilotez les modèles, le cycle Conformal STP (heuristique / shadow / actif), la dérive OCR et l'inférence rapide.",
)

try:
    status_data = client.get_mlops_status()
except Exception as exc:
    handle_api_error(exc, context="chargement du statut MLOps")
    st.stop()

clf_info = status_data.get("classifier") or {}
cal_info = status_data.get("stp_calibrator") or {}
drift_info = status_data.get("drift_monitoring") or {}

hitl_count = int(status_data.get("hitl_validated_documents", 0) or 0)
cv_f1 = float(clf_info.get("cv_f1_macro", 0.0) or 0.0)
rec_thresh = float(status_data.get("recommended_stp_threshold", 0.85) or 0.85)
cur_thresh = float(status_data.get("current_stp_threshold", 0.85) or 0.85)
deploy_mode = str(cal_info.get("deployment_mode") or "heuristic").lower()

kpi_strip(
    [
        {
            "label": "Version classifieur",
            "value": str(clf_info.get("model_version", "N/A")),
            "sub": f"Mode STP : {deploy_mode.upper()}",
            "tone": "neutral",
        },
        {
            "label": "CV F1-Macro",
            "value": f"{cv_f1 * 100:.1f} %",
            "sub": "Validation croisée groupée",
            "tone": "ok" if cv_f1 >= 0.85 else "warn",
        },
        {
            "label": "Dossiers HITL capitalisés",
            "value": str(hitl_count),
            "sub": f"Auto-retrain tous les {status_data.get('auto_retrain_interval', 5)} HITL",
            "tone": "ok" if hitl_count >= 20 else "neutral",
        },
        {
            "label": "Seuil STP recommandé",
            "value": f"{rec_thresh:.2f}",
            "sub": f"Actuel : {cur_thresh:.2f}",
            "tone": "ok" if abs(rec_thresh - cur_thresh) < 0.01 else "warn",
        },
    ]
)

tab_ops, tab_quality, tab_playground = st.tabs(
    [
        "Pilotage & Calibration STP",
        "Qualité modèle & Drift OCR",
        "Testeur d'inférence rapide",
    ]
)

with tab_ops:
    mode_kind = (
        "ok"
        if deploy_mode == "active"
        else ("warn" if deploy_mode == "shadow" else "neutral")
    )
    mode_label = {
        "heuristic": "Heuristique fixe (0,85) · < 20 dossiers HITL",
        "shadow": "Mode Shadow · calibration loggée sans écraser 0,85",
        "active": "Mode Actif · calibration Conformal opérationnelle",
    }.get(deploy_mode, deploy_mode.upper())

    section_title("Cycle de vie STPMetaCalibrator", "Heuristique → Shadow → Actif")
    st.markdown(status_chip(mode_label, mode_kind), unsafe_allow_html=True)

    min_active = int(cal_info.get("min_hitl_for_active", 60) or 60)
    obs_used = int(cal_info.get("hitl_observations_used", hitl_count) or 0)
    st.progress(
        min(1.0, obs_used / max(1, min_active)),
        text=f"Progression vers le mode actif Conformal : {obs_used} / {min_active} observations HITL",
    )

    if cal_info:
        c_m1, c_m2, c_m3, c_m4 = st.columns(4)
        c_m1.metric("ROC-AUC Calibrateur", f"{float(cal_info.get('roc_auc', 0.0)):.3f}")
        c_m2.metric("Brier Score", f"{float(cal_info.get('brier_score', 0.0)):.4f}")
        c_m3.metric(
            "Couverture cible",
            f"{float(cal_info.get('conformal_coverage_target', 0.90)) * 100:.0f} %",
        )
        shadow_t = cal_info.get("shadow_stp_threshold")
        c_m4.metric(
            "Seuil Shadow calculé",
            f"{float(shadow_t):.2f}" if shadow_t is not None else "—",
        )
        st.caption(
            f"Quantiles conformes : `q_stp = {float(cal_info.get('q_stp_safe', 0.0)):.3f}` · "
            f"`q_hitl = {float(cal_info.get('q_needs_hitl', 0.0)):.3f}` · "
            f"Couverture empirique : `{float(cal_info.get('empirical_conformal_coverage', 0.0)) * 100:.1f} %`"
        )

    if role in {"ADMIN", "ANALYST"}:
        section_title("Actions modèle", "Ré-entraînement à chaud & seuil")
        act_c1, act_c2 = st.columns([1.3, 1.7])
        with act_c1:
            if st.button(
                "Ré-entraîner sur les retours HITL",
                type="primary",
                use_container_width=True,
            ):
                try:
                    with st.spinner(
                        "Validation croisée groupée & calibration Conformal…"
                    ):
                        ret = client.retrain_models()
                    new_rep = ret["classifier_report"]
                    st.success(
                        f"Modèle `{new_rep['model_version']}` déployé "
                        f"(F1-Macro = {new_rep['cv_f1_macro'] * 100:.1f} %, "
                        f"{new_rep['train_samples']} échantillons dont {new_rep['hitl_samples']} HITL)."
                    )
                    st.rerun()
                except Exception as exc:
                    handle_api_error(exc, context="ré-entraînement HITL")
        with act_c2:
            if role == "ADMIN" and abs(rec_thresh - cur_thresh) >= 0.01:
                if st.button(
                    f"Appliquer le seuil Conformal recommandé ({rec_thresh:.2f})",
                    use_container_width=True,
                ):
                    try:
                        client.update_stp_threshold(rec_thresh)
                        st.success(
                            f"Seuil STP mis à jour à {rec_thresh:.2f} (couverture cible 90 %)."
                        )
                        st.rerun()
                    except Exception as exc:
                        handle_api_error(exc, context="mise à jour du seuil STP")
            else:
                st.info(
                    f"Ré-entraînement automatique tous les "
                    f"**{status_data.get('auto_retrain_interval', 5)}** dossiers validés en HITL."
                )

with tab_quality:
    left_col, right_col = st.columns(2, gap="large")

    with left_col:
        st.markdown("##### Matrice de confusion (K-Fold)")
        cm = clf_info.get("confusion_matrix") or []
        labels = clf_info.get("labels") or []
        if cm and labels and len(cm) == len(labels):
            fig_cm = px.imshow(
                cm,
                x=labels,
                y=labels,
                text_auto=True,
                color_continuous_scale=[
                    [0, "#E3F1EF"],
                    [0.5, "#0B6E63"],
                    [1, "#08554D"],
                ],
                labels={
                    "x": "Classe prédite",
                    "y": "Vérité terrain",
                    "color": "Docs",
                },
            )
            style_plotly(fig_cm, height=340)
            st.plotly_chart(fig_cm, use_container_width=True)
        else:
            st.info("Matrice disponible dès le premier cycle d'évaluation croisée.")

        st.markdown("##### Mémoire few-shot par type")
        fs_map = status_data.get("few_shot_memory_by_type") or {}
        df_fs = pd.DataFrame(
            [
                {"Type documentaire": k, "Exemples validés HITL": v}
                for k, v in fs_map.items()
            ]
        )
        st.dataframe(df_fs, use_container_width=True, hide_index=True)

    with right_col:
        st.markdown("##### Exactitude pré/post HITL")
        field_acc = status_data.get("field_accuracy_hitl") or {}
        if field_acc:
            df_acc = pd.DataFrame(
                [
                    {"Champ métier": k, "Exact match (%)": v}
                    for k, v in field_acc.items()
                ]
            ).sort_values("Exact match (%)", ascending=True)
            fig_acc = px.bar(
                df_acc,
                x="Exact match (%)",
                y="Champ métier",
                orientation="h",
                range_x=[0, 105],
                text_auto=".1f",
                color="Exact match (%)",
                color_continuous_scale=[
                    [0, "#B42318"],
                    [0.5, "#A85B12"],
                    [1, "#1F6B4A"],
                ],
            )
            style_plotly(fig_acc, height=340)
            st.plotly_chart(fig_acc, use_container_width=True)
        else:
            st.info(
                "Validez un premier document en HITL pour mesurer l'exactitude champ par champ."
            )

        st.markdown("##### Drift OCR & stabilité")
        if drift_info.get("drift_detected"):
            st.error(
                f"Alerte drift : confiance récente ({drift_info['recent_mean_confidence']:.2f}) "
                f"en baisse de {drift_info['confidence_delta']:.2f} "
                f"vs référence ({drift_info['baseline_confidence']:.2f})."
            )
        else:
            st.success(
                f"Stabilité nominale : confiance récente = "
                f"`{float(drift_info.get('recent_mean_confidence', 0.88)):.2f}` "
                f"(Δ = `{float(drift_info.get('confidence_delta', 0.0)):+.2f}` "
                f"sur {drift_info.get('sample_window', 0)} doc(s))."
            )

with tab_playground:
    section_title("Bac à sable inférence rapide", "POST /api/v1/predict/classify")
    st.caption(
        "Testez le classifieur en mémoire sans OCR/VLM et alimentez en direct les compteurs Prometheus "
        "(`documind_predictions_total` & `documind_stp_routing_total`)."
    )

    presets = {
        "Facture Maroc": (
            "FACTURE N° FAC-2026-0418 Date 15/11/2026 ATLAS LOGISTIQUE SARL ICE 001548792000045 "
            "Prestation transport routier Casablanca-Tanger Total HT 12000.00 MAD TVA 20% 2400.00 MAD "
            "Total TTC 14400.00 MAD Référence PO-2026-0142",
            "001548792000045",
        ),
        "Bon de commande": (
            "BON DE COMMANDE N° PO-2026-0199 Fournisseur MAGHREB TECH SOLUTIONS SA ICE 002398114000089 "
            "Serveurs rackables et licences annuelles Montant engagé HT 30000.00 MAD TVA 20% "
            "Montant Total TTC 36000.00 MAD Délai livraison 15 jours",
            "002398114000089",
        ),
        "RIB bancaire": (
            "RELEVE D'IDENTITE BANCAIRE (RIB) Titulaire ZENITH CLOUD INFRA SARL Banque Attijariwafa Bank "
            "IBAN MA64007780000123456789012345 Code BIC BCMAMAMC Agence Casablanca Anfa",
            "002871234000067",
        ),
        "Attestation fiscale": (
            "ATTESTATION DE REGULARITE FISCALE Direction Générale des Impôts Royaume du Maroc "
            "Certifie que la société DELTA MAINTENANCE MAROC SARL ICE 001765432000033 "
            "est en situation fiscale régulière valable jusqu'au 31/12/2026",
            "001765432000033",
        ),
    }

    p_cols = st.columns(len(presets))
    for col, (p_name, (p_txt, p_ice)) in zip(p_cols, presets.items()):
        with col:
            if st.button(p_name, use_container_width=True, key=f"preset_{p_name}"):
                st.session_state["mlops_play_text"] = p_txt
                st.session_state["mlops_play_ice"] = p_ice

    sample_text = st.text_area(
        "Texte OCR à classifier",
        value=st.session_state.get("mlops_play_text", presets["Facture Maroc"][0]),
        height=120,
    )
    sample_ice = st.text_input(
        "ICE fournisseur (optionnel)",
        value=st.session_state.get("mlops_play_ice", "001548792000045"),
    )

    if st.button("Lancer la prédiction", type="primary"):
        if not sample_text.strip():
            st.warning("Saisissez un extrait de texte avant de lancer la prédiction.")
        else:
            try:
                t0 = time.perf_counter()
                pred = client.quick_classify(sample_text.strip(), sample_ice or None)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                r_c1, r_c2, r_c3 = st.columns([1.2, 1.2, 1])
                with r_c1:
                    st.markdown("**Classe prédite**")
                    st.markdown(
                        status_chip(str(pred["classe"]), "info"),
                        unsafe_allow_html=True,
                    )
                with r_c2:
                    st.markdown("**Routage STP / HITL**")
                    st.markdown(
                        semantic_status_chip(pred["stp_decision"]),
                        unsafe_allow_html=True,
                    )
                with r_c3:
                    st.metric("Latence API", f"{elapsed_ms:.1f} ms")

                confidence_bar(
                    f"Confiance modèle ({pred.get('model_version', 'actif')})",
                    float(pred.get("confidence", 0.0)),
                    threshold=cur_thresh,
                )
            except Exception as exc:
                handle_api_error(exc, context="prédiction rapide /predict/classify")
