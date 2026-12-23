"""Système visuel DocuMind — esthétique bureau d'audit (cohérent sur les 6 modules)."""

from __future__ import annotations

import html
from typing import Any, Optional

import streamlit as st
from api_client import DocuMindAPIClient, clear_session

# Palette Plotly alignée sur le thème éditorial DocuMind
PLOTLY_COLORS = ["#0B6E63", "#1F4E5F", "#A85B12", "#5C6B7A", "#B42318", "#2A6F4E"]
PLOTLY_LAYOUT = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {"family": "IBM Plex Sans, sans-serif", "color": "#2A3038", "size": 12},
    "margin": {"l": 24, "r": 16, "t": 36, "b": 24},
    "colorway": PLOTLY_COLORS,
}

STATUS_STYLE_MAP: dict[str, tuple[str, str]] = {
    "AUTO_VALIDATED": ("STP · Auto-validé", "ok"),
    "VALIDATED": ("Validé HITL", "ok"),
    "NEEDS_REVIEW": ("À réviser HITL", "warn"),
    "REJECTED": ("Rejeté", "danger"),
    "PENDING": ("En attente", "neutral"),
    "LOW": ("Risque faible", "ok"),
    "MEDIUM": ("Risque modéré", "warn"),
    "HIGH": ("Risque élevé", "danger"),
    "STP": ("Routage STP", "ok"),
    "HITL": ("Revue HITL", "warn"),
}

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Serif:wght@500;600;700&display=swap');

:root {
  --dm-ink: #14171C;
  --dm-ink-soft: #2A3038;
  --dm-muted: #5C6570;
  --dm-line: #D0D5DC;
  --dm-paper: #E8ECF0;
  --dm-surface: #F4F6F8;
  --dm-panel: #FFFFFF;
  --dm-accent: #0B6E63;
  --dm-accent-deep: #08554D;
  --dm-accent-soft: #E3F1EF;
  --dm-warn: #A85B12;
  --dm-warn-soft: #F7EBD9;
  --dm-danger: #B42318;
  --dm-danger-soft: #F8E6E4;
  --dm-ok: #1F6B4A;
  --dm-ok-soft: #E3F0EA;
  --dm-radius: 6px;
  --dm-font: "IBM Plex Sans", "Segoe UI", sans-serif;
  --dm-display: "IBM Plex Serif", Georgia, serif;
}

html, body, [class*="css"] {
  font-family: var(--dm-font) !important;
}

.stApp {
  background-color: var(--dm-surface);
  background-image:
    linear-gradient(180deg, rgba(244,246,248,.92) 0%, rgba(232,236,240,.97) 100%),
    repeating-linear-gradient(
      -18deg,
      transparent,
      transparent 11px,
      rgba(20,23,28,.018) 11px,
      rgba(20,23,28,.018) 12px
    );
  color: var(--dm-ink);
}

[data-testid="stHeader"] {
  background: rgba(244,246,248,.88);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid rgba(208,213,220,.55);
}

[data-testid="stToolbar"] { right: 1rem; }

[data-testid="stSidebar"] {
  background: var(--dm-ink) !important;
  border-right: 1px solid #0c0e11;
}

[data-testid="stSidebar"] > div:first-child {
  background: var(--dm-ink);
}

[data-testid="stSidebar"] * {
  color: #D7DCE2 !important;
}

[data-testid="stSidebar"] .stMarkdown strong {
  color: #F4F6F8 !important;
}

[data-testid="stSidebar"] .stCaption,
[data-testid="stSidebar"] small {
  color: #8B949E !important;
}

[data-testid="stSidebar"] .stButton > button {
  background: transparent !important;
  border: 1px solid #3A424C !important;
  color: #E8ECF0 !important;
  font-weight: 600;
}

[data-testid="stSidebar"] .stButton > button:hover {
  border-color: var(--dm-accent) !important;
  background: rgba(11,110,99,.18) !important;
  color: #fff !important;
}

[data-testid="stSidebarNav"] a {
  border-radius: 5px !important;
  margin: 2px 0 !important;
  transition: background .15s ease;
}

[data-testid="stSidebarNav"] a:hover {
  background: rgba(255,255,255,.06) !important;
}

[data-testid="stSidebarNav"] a[aria-current="page"] {
  background: rgba(11,110,99,.25) !important;
  border-left: 3px solid #35A79C;
}

[data-testid="stSidebarNav"] a span {
  font-weight: 500 !important;
  letter-spacing: .01em;
}

.block-container {
  max-width: 1400px;
  padding-top: 4.5rem;
  padding-bottom: 3.5rem;
}

/* —— En-tête de page —— */
.dm-hero {
  position: relative;
  margin: 0 0 1.4rem;
  padding: 0 0 1.05rem;
  border-bottom: 1px solid var(--dm-line);
  animation: dm-rise .38s ease-out both;
}

.dm-hero::before {
  content: "";
  position: absolute;
  left: 0;
  bottom: -1px;
  width: 78px;
  height: 2px;
  background: var(--dm-accent);
}

.dm-brand-row {
  display: flex;
  align-items: baseline;
  gap: .65rem;
  margin-bottom: .45rem;
}

.dm-brand-mark {
  font-family: var(--dm-display);
  font-size: 1.05rem;
  font-weight: 700;
  letter-spacing: -.02em;
  color: var(--dm-ink);
}

.dm-brand-sep {
  color: var(--dm-line);
  font-weight: 300;
}

.dm-eyebrow {
  font-family: var(--dm-font);
  font-size: .68rem;
  font-weight: 600;
  letter-spacing: .14em;
  text-transform: uppercase;
  color: var(--dm-accent);
}

.dm-hero h1 {
  margin: 0;
  font-family: var(--dm-display) !important;
  font-size: clamp(1.5rem, 2.3vw, 2.02rem);
  font-weight: 600;
  line-height: 1.18;
  letter-spacing: -.03em;
  color: var(--dm-ink);
}

.dm-hero p {
  margin: .45rem 0 0;
  max-width: 48rem;
  font-size: .95rem;
  line-height: 1.5;
  color: var(--dm-muted);
}

/* —— Login —— */
.dm-login-brand {
  position: relative;
  padding: 2.1rem 2rem 1.95rem;
  background:
    linear-gradient(145deg, #14171C 0%, #1F2A2E 55%, #0B3D38 100%);
  color: #F4F6F8;
  border-radius: var(--dm-radius);
  overflow: hidden;
  box-shadow: 0 10px 28px rgba(20,23,28,.12);
}

.dm-login-brand::after {
  content: "";
  position: absolute;
  inset: 0;
  background:
    radial-gradient(ellipse 70% 50% at 85% 15%, rgba(11,110,99,.38), transparent 60%),
    repeating-linear-gradient(
      90deg,
      transparent,
      transparent 47px,
      rgba(255,255,255,.035) 47px,
      rgba(255,255,255,.035) 48px
    );
  pointer-events: none;
}

.dm-login-brand > * { position: relative; z-index: 1; }

.dm-login-brand .dm-wordmark {
  font-family: var(--dm-display);
  font-size: 2.3rem;
  font-weight: 700;
  letter-spacing: -.04em;
  margin: 0 0 .35rem;
  line-height: 1.05;
}

.dm-login-brand .dm-tagline {
  font-size: .92rem;
  color: rgba(244,246,248,.76);
  max-width: 26rem;
  line-height: 1.5;
  margin: 0 0 1.85rem;
}

.dm-login-points {
  list-style: none;
  padding: 0;
  margin: 0;
  display: flex;
  flex-direction: column;
  gap: .85rem;
}

.dm-login-points li {
  display: grid;
  grid-template-columns: 6.8rem 1fr;
  gap: .85rem;
  align-items: start;
  padding-top: .78rem;
  border-top: 1px solid rgba(255,255,255,.1);
  font-size: .88rem;
  line-height: 1.45;
  color: rgba(244,246,248,.85);
}

.dm-login-points strong {
  font-family: var(--dm-display);
  font-size: .76rem;
  letter-spacing: .06em;
  text-transform: uppercase;
  color: #8FD4CB;
  white-space: nowrap;
}

.dm-login-form-wrap {
  padding: 0 0 .2rem;
}

.dm-login-header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: .45rem .75rem;
  margin-bottom: .35rem;
}

.dm-login-header h2 {
  font-family: var(--dm-display);
  font-size: 1.4rem;
  font-weight: 600;
  margin: 0;
  color: var(--dm-ink);
  white-space: nowrap;
  flex-shrink: 0;
}

.dm-login-form-wrap .dm-form-hint {
  color: var(--dm-muted);
  font-size: .86rem;
  margin: 0 0 .35rem;
}

.dm-login-meta {
  font-size: .76rem;
  color: var(--dm-muted);
  line-height: 1.4;
  overflow-wrap: anywhere;
  padding-bottom: .75rem;
  margin: 0 0 .4rem;
  border-bottom: 1px solid var(--dm-line);
}

.dm-login-meta code {
  font-size: .73rem;
  background: var(--dm-surface);
  color: var(--dm-ink-soft);
  padding: .1rem .35rem;
  border-radius: 3px;
  border: 1px solid var(--dm-line);
  overflow-wrap: anywhere;
}

[data-testid="stForm"] {
  background: var(--dm-panel) !important;
  border: 1px solid var(--dm-line) !important;
  border-top: 3px solid var(--dm-accent) !important;
  border-radius: var(--dm-radius) !important;
  padding: 1.45rem 1.5rem 1.35rem !important;
  box-shadow: 0 10px 28px rgba(20,23,28,.06);
}

[data-testid="stForm"] [data-baseweb="input"] {
  background: #F8FAFC !important;
  border: 1px solid var(--dm-line) !important;
  border-radius: var(--dm-radius) !important;
}

[data-testid="stForm"] [data-testid="stFormSubmitButton"] > button[kind="primary"],
[data-testid="stForm"] [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"] {
  background: var(--dm-accent) !important;
  border-color: var(--dm-accent) !important;
  color: #fff !important;
  font-weight: 600 !important;
  min-height: 2.6rem !important;
  border-radius: var(--dm-radius) !important;
}

[data-testid="stForm"] [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover,
[data-testid="stForm"] [data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"]:hover {
  background: var(--dm-accent-deep) !important;
  border-color: var(--dm-accent-deep) !important;
}

/* —— Cartes modules cliquables —— */
.dm-module-card-box {
  background: var(--dm-panel);
  border: 1px solid var(--dm-line);
  border-top: 3px solid var(--dm-accent);
  border-radius: var(--dm-radius);
  padding: 1rem 1.1rem .95rem;
  min-height: 8.1rem;
  margin-bottom: .45rem;
  transition: transform .15s ease, box-shadow .15s ease, border-color .15s ease;
}

.dm-module-card-box:hover {
  transform: translateY(-2px);
  box-shadow: 0 6px 18px rgba(20,23,28,.07);
  border-color: var(--dm-accent);
}

.dm-module-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: .35rem .5rem;
  margin-bottom: .4rem;
}

.dm-module-idx {
  font-family: var(--dm-display);
  font-size: .72rem;
  font-weight: 700;
  letter-spacing: .12em;
  color: var(--dm-accent);
}

.dm-module-card-box h3 {
  font-family: var(--dm-display);
  font-size: 1.05rem;
  font-weight: 600;
  margin: 0 0 .35rem;
  color: var(--dm-ink);
  letter-spacing: -.02em;
}

.dm-module-card-box p {
  margin: 0;
  font-size: .84rem;
  line-height: 1.45;
  color: var(--dm-muted);
}

/* —— KPI Strip riche —— */
.dm-kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: .8rem;
  margin: .3rem 0 1.25rem;
}

.dm-kpi-card {
  background: var(--dm-panel);
  border: 1px solid var(--dm-line);
  border-top: 3px solid var(--dm-accent);
  border-radius: var(--dm-radius);
  padding: .9rem 1rem;
}

.dm-kpi-card.warn { border-top-color: var(--dm-warn); }
.dm-kpi-card.danger { border-top-color: var(--dm-danger); }
.dm-kpi-card.ok { border-top-color: var(--dm-ok); }
.dm-kpi-card.neutral { border-top-color: #5C6B7A; }

.dm-kpi-label {
  font-size: .72rem;
  font-weight: 600;
  letter-spacing: .06em;
  text-transform: uppercase;
  color: var(--dm-muted);
}

.dm-kpi-value {
  font-family: var(--dm-display);
  font-size: 1.65rem;
  font-weight: 700;
  color: var(--dm-ink);
  letter-spacing: -.02em;
  margin: .2rem 0 .15rem;
  line-height: 1.15;
}

.dm-kpi-sub {
  font-size: .78rem;
  color: var(--dm-muted);
}

/* —— Section —— */
.dm-section {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 1rem;
  margin: 1.5rem 0 .85rem;
  padding-bottom: .5rem;
  border-bottom: 1px solid var(--dm-line);
}

.dm-section h2 {
  margin: 0;
  font-family: var(--dm-display) !important;
  font-size: 1.18rem !important;
  font-weight: 600 !important;
  letter-spacing: -.02em;
  color: var(--dm-ink) !important;
}

.dm-section span {
  font-size: .75rem;
  color: var(--dm-muted);
  letter-spacing: .05em;
  text-transform: uppercase;
}

/* —— Chips statut —— */
.dm-chip {
  display: inline-flex;
  align-items: center;
  gap: .35rem;
  padding: .2rem .55rem;
  font-size: .71rem;
  font-weight: 650;
  letter-spacing: .04em;
  text-transform: uppercase;
  border: 1px solid transparent;
  border-radius: 3px;
  line-height: 1.25;
  max-width: 100%;
  white-space: normal;
  overflow-wrap: anywhere;
}

.dm-chip.ok { background: var(--dm-ok-soft); color: var(--dm-ok); border-color: #B7D6C7; }
.dm-chip.warn { background: var(--dm-warn-soft); color: var(--dm-warn); border-color: #E5CBA3; }
.dm-chip.danger { background: var(--dm-danger-soft); color: var(--dm-danger); border-color: #E5B8B4; }
.dm-chip.info { background: var(--dm-accent-soft); color: var(--dm-accent-deep); border-color: #B5D4CF; }
.dm-chip.neutral { background: #EEF1F4; color: var(--dm-ink-soft); border-color: var(--dm-line); }

/* —— Barre de confiance visuelle —— */
.dm-conf-wrap {
  margin: .35rem 0 .65rem;
}

.dm-conf-head {
  display: flex;
  justify-content: space-between;
  font-size: .78rem;
  color: var(--dm-muted);
  margin-bottom: .25rem;
}

.dm-conf-track {
  height: 7px;
  background: #E2E6EC;
  border-radius: 4px;
  overflow: hidden;
}

.dm-conf-fill {
  height: 100%;
  border-radius: 4px;
  transition: width .25s ease;
}

/* —— Carte citation RAG / Preuve —— */
.dm-citation-card {
  background: #FAFBFC;
  border: 1px solid var(--dm-line);
  border-left: 3px solid var(--dm-accent);
  border-radius: var(--dm-radius);
  padding: .8rem 1rem;
  margin-bottom: .55rem;
}

.dm-citation-top {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: .45rem;
  margin-bottom: .35rem;
}

.dm-citation-title {
  font-weight: 650;
  color: var(--dm-ink);
  font-size: .92rem;
}

.dm-citation-meta {
  font-size: .78rem;
  color: var(--dm-muted);
  margin-bottom: .45rem;
}

.dm-citation-quote {
  margin: 0;
  padding: .45rem .7rem;
  background: #FFFFFF;
  border-left: 2px solid #B5D4CF;
  font-size: .84rem;
  color: var(--dm-ink-soft);
  font-style: italic;
}

/* —— Bannière focus HITL / Empty state —— */
.dm-dossier-banner {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: .75rem;
  background: var(--dm-panel);
  border: 1px solid var(--dm-line);
  border-left: 4px solid var(--dm-accent);
  border-radius: var(--dm-radius);
  padding: .75rem 1rem;
  margin: .5rem 0 1rem;
}

.dm-empty-box {
  background: var(--dm-panel);
  border: 1px dashed var(--dm-line);
  border-radius: var(--dm-radius);
  padding: 2rem 1.5rem;
  text-align: center;
  margin: 1rem 0;
}

.dm-empty-box h3 {
  font-family: var(--dm-display);
  margin: 0 0 .35rem;
  color: var(--dm-ink);
  font-size: 1.15rem;
}

.dm-empty-box p {
  margin: 0;
  color: var(--dm-muted);
  font-size: .9rem;
}

/* —— Sidebar —— */
.dm-sidebar-brand {
  padding: .15rem 0 1rem;
  border-bottom: 1px solid #2A3038;
  margin-bottom: .9rem;
}

.dm-sidebar-brand .mark {
  font-family: var(--dm-display);
  font-size: 1.2rem;
  font-weight: 700;
  color: #F4F6F8 !important;
  letter-spacing: -.02em;
}

.dm-sidebar-brand .sub {
  margin-top: .2rem;
  font-size: .7rem;
  letter-spacing: .11em;
  text-transform: uppercase;
  color: #8FD4CB !important;
}

.dm-sidebar-user {
  display: flex;
  align-items: center;
  gap: .7rem;
  padding: .75rem 0 .95rem;
  border-bottom: 1px solid #2A3038;
  margin-bottom: .85rem;
}

.dm-avatar {
  width: 34px;
  height: 34px;
  border-radius: 50%;
  background: rgba(11,110,99,.35);
  border: 1px solid #35A79C;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: .8rem;
  font-weight: 700;
  color: #E3F1EF !important;
  flex-shrink: 0;
}

.dm-sidebar-user .name {
  font-weight: 600;
  color: #F4F6F8 !important;
  font-size: .9rem;
  line-height: 1.25;
}

.dm-sidebar-user .role {
  margin-top: .15rem;
  font-size: .7rem;
  letter-spacing: .08em;
  text-transform: uppercase;
  color: #8FD4CB !important;
}

.dm-sidebar-status {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: .5rem .65rem;
  background: rgba(255,255,255,.04);
  border: 1px solid #2A3038;
  border-radius: 5px;
  margin-bottom: .75rem;
  font-size: .76rem;
}

.dm-dot {
  display: inline-block;
  width: 8px;
  height: 8px;
  border-radius: 50%;
  margin-right: .4rem;
}

.dm-dot.up { background: #2ECC71; box-shadow: 0 0 6px rgba(46,204,113,.6); }
.dm-dot.down { background: #E74C3C; box-shadow: 0 0 6px rgba(231,76,60,.6); }
.dm-dot.warn { background: #F39C12; }

/* —— Métriques Streamlit —— */
[data-testid="stMetric"] {
  background: var(--dm-panel);
  border: 1px solid var(--dm-line);
  border-radius: var(--dm-radius);
  padding: .85rem 1rem;
  box-shadow: none;
}

[data-testid="stMetricLabel"] {
  color: var(--dm-muted) !important;
  font-weight: 600 !important;
  font-size: .75rem !important;
  letter-spacing: .04em;
  text-transform: uppercase;
}

[data-testid="stMetricValue"] {
  color: var(--dm-ink) !important;
  font-family: var(--dm-display) !important;
  font-weight: 600 !important;
  font-size: 1.5rem !important;
  letter-spacing: -.02em;
}

[data-testid="stExpander"] {
  border: 1px solid var(--dm-line) !important;
  border-radius: var(--dm-radius) !important;
  background: var(--dm-panel) !important;
  overflow: hidden;
}

.stTabs [data-baseweb="tab-list"] {
  gap: 0;
  background: transparent;
  padding: 0;
  border-bottom: 1px solid var(--dm-line);
  border-radius: 0;
}

.stTabs [data-baseweb="tab"] {
  border-radius: 0;
  font-weight: 600;
  padding: .65rem 1.05rem;
  border-bottom: 2px solid transparent;
  background: transparent !important;
}

.stTabs [aria-selected="true"] {
  color: var(--dm-accent) !important;
  border-bottom-color: var(--dm-accent) !important;
  box-shadow: none !important;
  background: transparent !important;
}

.stButton > button,
.stDownloadButton > button {
  border-radius: var(--dm-radius) !important;
  min-height: 2.45rem;
  font-weight: 600;
  font-family: var(--dm-font) !important;
  border: 1px solid var(--dm-line) !important;
  box-shadow: none !important;
  transition: background .15s ease, border-color .15s ease, color .15s ease;
}

.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"] {
  background: var(--dm-accent) !important;
  border-color: var(--dm-accent) !important;
  color: #fff !important;
}

.stButton > button[kind="primary"]:hover {
  background: var(--dm-accent-deep) !important;
  border-color: var(--dm-accent-deep) !important;
}

.stTextInput input,
.stNumberInput input,
.stSelectbox [data-baseweb="select"] > div,
.stTextArea textarea,
.stMultiSelect [data-baseweb="select"] > div {
  border-radius: var(--dm-radius) !important;
  border-color: var(--dm-line) !important;
  font-family: var(--dm-font) !important;
}

[data-testid="stDataFrame"],
[data-testid="stDataEditor"] {
  border: 1px solid var(--dm-line);
  border-radius: var(--dm-radius);
  overflow: hidden;
  background: var(--dm-panel);
}

[data-testid="stChatMessage"] {
  background: var(--dm-panel);
  border: 1px solid var(--dm-line);
  border-radius: var(--dm-radius);
  padding: .9rem 1.05rem;
  margin-bottom: .7rem;
}

div[data-testid="stAlert"] {
  border-radius: var(--dm-radius);
  border-left-width: 3px;
}

hr {
  border: none;
  border-top: 1px solid var(--dm-line);
  margin: 1.35rem 0;
}

@keyframes dm-rise {
  from { opacity: 0; transform: translateY(7px); }
  to { opacity: 1; transform: translateY(0); }
}

@media (max-width: 768px) {
  .block-container { padding-top: 4rem; padding-left: .85rem; padding-right: .85rem; }
  .dm-hero h1 { font-size: 1.38rem; }
  .dm-login-points li { grid-template-columns: 1fr; gap: .25rem; }
}
</style>
"""


def apply_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, description: str = "") -> None:
    apply_theme()
    desc_html = f"<p>{html.escape(description)}</p>" if description else ""
    st.markdown(
        (
            '<div class="dm-hero">'
            '<div class="dm-brand-row">'
            '<span class="dm-brand-mark">DocuMind</span>'
            '<span class="dm-brand-sep">/</span>'
            f'<span class="dm-eyebrow">{html.escape(eyebrow)}</span>'
            "</div>"
            f"<h1>{html.escape(title)}</h1>"
            f"{desc_html}"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def section_title(title: str, hint: str = "") -> None:
    hint_html = f"<span>{html.escape(hint)}</span>" if hint else ""
    st.markdown(
        f'<div class="dm-section"><h2>{html.escape(title)}</h2>{hint_html}</div>',
        unsafe_allow_html=True,
    )


def status_chip(label: str, kind: str = "neutral") -> str:
    safe_kind = (
        kind if kind in {"ok", "warn", "danger", "info", "neutral"} else "neutral"
    )
    return f'<span class="dm-chip {safe_kind}">{html.escape(label)}</span>'


def semantic_status_chip(raw_code: Optional[str]) -> str:
    """Mappe un code statut/risque métier vers une puce colorée cohérente."""
    code = str(raw_code or "N/A").upper()
    label, kind = STATUS_STYLE_MAP.get(code, (code, "neutral"))
    return status_chip(label, kind)


def render_status_chip(label: str, kind: str = "neutral") -> None:
    st.markdown(status_chip(label, kind), unsafe_allow_html=True)


def kpi_strip(cards: list[dict[str, str]]) -> None:
    """Affiche une rangée de cartes KPI éditoriales avec bordure d'accent."""
    blocks = []
    for card in cards:
        tone = card.get("tone", "")
        safe_tone = tone if tone in {"ok", "warn", "danger", "neutral"} else ""
        sub = card.get("sub", "")
        sub_html = f'<div class="dm-kpi-sub">{html.escape(sub)}</div>' if sub else ""
        blocks.append(
            f'<div class="dm-kpi-card {safe_tone}">'
            f'<div class="dm-kpi-label">{html.escape(card.get("label", ""))}</div>'
            f'<div class="dm-kpi-value">{html.escape(card.get("value", ""))}</div>'
            f"{sub_html}"
            "</div>"
        )
    st.markdown(
        f'<div class="dm-kpi-grid">{"".join(blocks)}</div>', unsafe_allow_html=True
    )


def confidence_bar(label: str, score: float, threshold: float = 0.85) -> None:
    """Affiche une jauge de confiance compacte colorée selon le seuil STP."""
    pct = max(0.0, min(100.0, float(score) * 100.0))
    if score >= threshold:
        color = "#1F6B4A"
    elif score >= 0.65:
        color = "#A85B12"
    else:
        color = "#B42318"
    st.markdown(
        (
            '<div class="dm-conf-wrap">'
            f'<div class="dm-conf-head"><span>{html.escape(label)}</span>'
            f"<strong>{pct:.1f} %</strong></div>"
            '<div class="dm-conf-track">'
            f'<div class="dm-conf-fill" style="width:{pct:.1f}%;background:{color};"></div>'
            "</div></div>"
        ),
        unsafe_allow_html=True,
    )


def empty_state(
    title: str,
    description: str,
    cta_label: Optional[str] = None,
    target_page: Optional[str] = None,
) -> None:
    """Affiche un état vide soigné avec bouton d'action optionnel."""
    st.markdown(
        (
            '<div class="dm-empty-box">'
            f"<h3>{html.escape(title)}</h3>"
            f"<p>{html.escape(description)}</p>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )
    if cta_label and target_page:
        col_l, col_c, col_r = st.columns([1.4, 1.2, 1.4])
        with col_c:
            if st.button(cta_label, type="primary", use_container_width=True):
                st.switch_page(target_page)


def module_cards(items: list[dict[str, Any]]) -> None:
    """Affiche une grille de cartes modules interactives (3 colonnes) avec navigation directe."""
    for row_start in range(0, len(items), 3):
        row_items = items[row_start : row_start + 3]
        cols = st.columns(3, gap="medium")
        for col, it in zip(cols, row_items):
            with col:
                badge = it.get("badge")
                badge_kind = it.get("badge_kind", "info")
                badge_html = status_chip(str(badge), str(badge_kind)) if badge else ""
                st.markdown(
                    (
                        '<div class="dm-module-card-box">'
                        '<div class="dm-module-head">'
                        f'<span class="dm-module-idx">{html.escape(str(it.get("index", "")))}</span>'
                        f"{badge_html}"
                        "</div>"
                        f'<h3>{html.escape(str(it.get("title", "")))}</h3>'
                        f'<p>{html.escape(str(it.get("blurb", "")))}</p>'
                        "</div>"
                    ),
                    unsafe_allow_html=True,
                )
                target = it.get("page")
                if target:
                    btn_label = str(it.get("cta") or f"Ouvrir {it.get('title', '')} →")
                    if st.button(
                        btn_label,
                        key=f"dm_nav_{it.get('index', row_start)}",
                        use_container_width=True,
                    ):
                        st.switch_page(str(target))


def login_brand_panel() -> None:
    st.markdown(
        (
            '<div class="dm-login-brand">'
            '<div class="dm-wordmark">DocuMind AI</div>'
            '<p class="dm-tagline">'
            "Plateforme de conformité Procure-to-Pay — extraction documentaire multimodale, "
            "moteur de règles R1–R9, détection de fraude explicable et audit RAG."
            "</p>"
            '<ul class="dm-login-points">'
            "<li><strong>Vision</strong><span>OCR dual (Tesseract/Paddle), VLM et extraction structurée Pydantic v2.</span></li>"
            "<li><strong>Fraude ML</strong><span>Règles métier R1–R9, SHAP, forensique image ELA et dédoublonnage vectoriel.</span></li>"
            "<li><strong>MLOps</strong><span>Active Learning HITL, calibration Conformal STP et monitoring Prometheus.</span></li>"
            "<li><strong>Audit RAG</strong><span>Recherche hybride SQL + pgvector avec citations vérifiées vers le poste HITL.</span></li>"
            "</ul>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=20, show_spinner=False)
def _cached_health_and_pending(base_url: str, token: str) -> tuple[dict[str, Any], int]:
    """Interroge /health et le compteur NEEDS_REVIEW avec cache léger (20 s)."""
    client = DocuMindAPIClient(base_url=base_url, token=token)
    health = client.check_health()
    pending_hitl = 0
    if health.get("status") == "UP" and token:
        try:
            listing = client.list_documents(status="NEEDS_REVIEW", limit=1)
            pending_hitl = int(listing.get("total", 0) or 0)
        except Exception:
            pending_hitl = 0
    return health, pending_hitl


def _initials(name: str) -> str:
    parts = [p for p in name.strip().split() if p]
    if not parts:
        return "DM"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def sidebar_profile() -> None:
    profile = st.session_state.get("user_profile", {})
    role = st.session_state.get("user_role", "ANALYST")
    name = str(profile.get("full_name") or profile.get("email") or "Utilisateur")
    token = str(st.session_state.get("jwt_token") or "")
    client = DocuMindAPIClient()
    health, pending_hitl = _cached_health_and_pending(client.base_url, token)

    api_status = str(health.get("status", "DOWN")).upper()
    dot_cls = (
        "up" if api_status == "UP" else ("warn" if api_status == "DEGRADED" else "down")
    )
    status_label = (
        "API en ligne"
        if api_status == "UP"
        else ("API dégradée" if api_status == "DEGRADED" else "API hors ligne")
    )

    with st.sidebar:
        st.markdown(
            '<div class="dm-sidebar-brand"><div class="mark">DocuMind AI</div>'
            '<div class="sub">Conformité Achats · P2P</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            (
                '<div class="dm-sidebar-user">'
                f'<div class="dm-avatar">{html.escape(_initials(name))}</div>'
                f'<div><div class="name">{html.escape(name)}</div>'
                f'<div class="role">{html.escape(str(role))}</div></div>'
                "</div>"
            ),
            unsafe_allow_html=True,
        )
        pending_badge = (
            f'<span style="color:#F5B041;font-weight:700;">{pending_hitl} HITL</span>'
            if pending_hitl > 0
            else '<span style="color:#8FD4CB;">0 HITL</span>'
        )
        st.markdown(
            (
                '<div class="dm-sidebar-status">'
                f'<span><span class="dm-dot {dot_cls}"></span>{html.escape(status_label)}</span>'
                f"{pending_badge}"
                "</div>"
            ),
            unsafe_allow_html=True,
        )
        if pending_hitl > 0 and st.button(
            f"Traiter la file HITL ({pending_hitl})",
            use_container_width=True,
            key="dm_sidebar_hitl_cta",
        ):
            st.switch_page("pages/2_Validation_HITL.py")

        if st.button("Se déconnecter", use_container_width=True, key="dm_logout"):
            clear_session()
            _cached_health_and_pending.clear()
            st.rerun()


def style_plotly(fig: Any, height: Optional[int] = None) -> Any:
    """Applique le layout institutionnel à une figure Plotly."""
    layout = dict(PLOTLY_LAYOUT)
    if height is not None:
        layout["height"] = height
    fig.update_layout(**layout)
    fig.update_xaxes(
        gridcolor="rgba(208,213,220,.55)", zerolinecolor="rgba(208,213,220,.8)"
    )
    fig.update_yaxes(
        gridcolor="rgba(208,213,220,.55)", zerolinecolor="rgba(208,213,220,.8)"
    )
    return fig
