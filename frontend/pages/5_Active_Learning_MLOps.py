"""Page 5 : Active Learning HITL, registre de modèles & monitoring drift."""

import pandas as pd
import plotly.express as px
import streamlit as st
from api_client import require_authenticated_client
from ui import page_header, section_title, sidebar_profile, style_plotly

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
    "Pilotez les modèles, la mémoire HITL, le seuil STP et la dérive OCR.",
)

status_data = client.get_mlops_status()
clf_info = status_data.get("classifier") or {}
cal_info = status_data.get("stp_calibrator") or {}
drift_info = status_data.get("drift_monitoring") or {}

k1, k2, k3, k4 = st.columns(4)
k1.metric("Version classifieur", str(clf_info.get("model_version", "N/A")))
k2.metric("CV F1-Macro", f"{float(clf_info.get('cv_f1_macro', 0.0)) * 100:.1f} %")
k3.metric(
    "Dossiers HITL capitalisés", str(status_data.get("hitl_validated_documents", 0))
)
k4.metric(
    "Seuil STP recommandé",
    f"{float(status_data.get('recommended_stp_threshold', 0.85)):.2f}",
    delta=f"Actuel : {float(status_data.get('current_stp_threshold', 0.85)):.2f}",
)

if role in {"ADMIN", "ANALYST"}:
    section_title("Actions modèle", "Ré-entraînement & seuil")
    act_c1, act_c2 = st.columns([1.3, 1.7])
    with act_c1:
        if st.button(
            "Ré-entraîner sur les retours HITL",
            type="primary",
            use_container_width=True,
        ):
            with st.spinner("Validation croisée 4-fold & calibration Conformal…"):
                ret = client.retrain_models()
            new_rep = ret["classifier_report"]
            st.success(
                f"Modèle `{new_rep['model_version']}` déployé "
                f"(F1-Macro = {new_rep['cv_f1_macro'] * 100:.1f} %, "
                f"{new_rep['train_samples']} échantillons dont {new_rep['hitl_samples']} HITL)."
            )
            st.rerun()
    with act_c2:
        rec_t = float(status_data.get("recommended_stp_threshold", 0.85))
        cur_t = float(status_data.get("current_stp_threshold", 0.85))
        if role == "ADMIN" and abs(rec_t - cur_t) >= 0.01:
            if st.button(
                f"Appliquer le seuil Conformal recommandé ({rec_t:.2f})",
                use_container_width=True,
            ):
                client.update_stp_threshold(rec_t)
                st.success(
                    f"Seuil STP mis à jour à {rec_t:.2f} (couverture cible 90 %)."
                )
                st.rerun()
        else:
            st.info(
                f"Ré-entraînement automatique tous les "
                f"**{status_data.get('auto_retrain_interval', 5)}** dossiers validés en HITL."
            )

section_title("Qualité modèle", "Confusion · few-shot · drift")
left_col, right_col = st.columns(2)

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
            color_continuous_scale=[[0, "#E3F1EF"], [0.5, "#0B6E63"], [1, "#08554D"]],
            labels={"x": "Classe prédite", "y": "Vérité terrain", "color": "Docs"},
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
            [{"Champ métier": k, "Exact match (%)": v} for k, v in field_acc.items()]
        ).sort_values("Exact match (%)", ascending=True)
        fig_acc = px.bar(
            df_acc,
            x="Exact match (%)",
            y="Champ métier",
            orientation="h",
            range_x=[0, 105],
            text_auto=".1f",
            color="Exact match (%)",
            color_continuous_scale=[[0, "#B42318"], [0.5, "#A85B12"], [1, "#1F6B4A"]],
        )
        style_plotly(fig_acc, height=340)
        st.plotly_chart(fig_acc, use_container_width=True)
    else:
        st.info(
            "Validez un premier document en HITL pour mesurer l'exactitude champ par champ."
        )

    st.markdown("##### Drift OCR & calibration")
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

    if cal_info:
        st.markdown(
            f"- **ROC-AUC méta-calibrateur STP** : `{cal_info.get('roc_auc', 0.0):.3f}` · "
            f"**Brier** : `{cal_info.get('brier_score', 0.0):.4f}`\n"
            f"- **Couverture Conformal (1 − α)** : "
            f"`{float(cal_info.get('conformal_coverage_target', 0.90)) * 100:.0f} %` "
            f"(`q_stp = {cal_info.get('q_stp_safe', 0.0):.3f}`, "
            f"`q_hitl = {cal_info.get('q_needs_hitl', 0.0):.3f}`)"
        )
