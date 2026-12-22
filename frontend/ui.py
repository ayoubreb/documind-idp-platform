"""Système visuel DocuMind — esthétique bureau d'audit (pas de look SaaS générique)."""

from __future__ import annotations

import html
from typing import Optional

import streamlit as st

# Palette Plotly alignée sur le thème
PLOTLY_COLORS = ["#0B6E63", "#1F4E5F", "#A85B12", "#5C6B7A", "#B42318", "#2A6F4E"]
PLOTLY_LAYOUT = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {"family": "IBM Plex Sans, sans-serif", "color": "#2A3038", "size": 12},
    "margin": {"l": 24, "r": 16, "t": 36, "b": 24},
    "colorway": PLOTLY_COLORS,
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
  color: #fff !important;
}

[data-testid="stSidebarNav"] a {
  border-radius: 4px !important;
  margin: 2px 0 !important;
}

[data-testid="stSidebarNav"] a span {
  font-weight: 500 !important;
  letter-spacing: .01em;
}

.block-container {
  max-width: 1380px;
  padding-top: 1.6rem;
  padding-bottom: 3.5rem;
}

/* —— En-tête de page —— */
.dm-hero {
  position: relative;
  margin: 0 0 1.5rem;
  padding: 0 0 1.15rem;
  border-bottom: 1px solid var(--dm-line);
  animation: dm-rise .45s ease-out both;
}

.dm-hero::before {
  content: "";
  position: absolute;
  left: 0;
  bottom: -1px;
  width: 72px;
  height: 2px;
  background: var(--dm-accent);
}

.dm-brand-row {
  display: flex;
  align-items: baseline;
  gap: .65rem;
  margin-bottom: .55rem;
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
  font-size: clamp(1.55rem, 2.4vw, 2.05rem);
  font-weight: 600;
  line-height: 1.18;
  letter-spacing: -.03em;
  color: var(--dm-ink);
}

.dm-hero p {
  margin: .55rem 0 0;
  max-width: 42rem;
  font-size: .98rem;
  line-height: 1.55;
  color: var(--dm-muted);
}

/* —— Login —— */
.dm-login-shell {
  display: grid;
  grid-template-columns: 1.15fr .85fr;
  gap: 2.5rem;
  align-items: stretch;
  min-height: 62vh;
  margin-top: .5rem;
  animation: dm-rise .5s ease-out both;
}

.dm-login-brand {
  position: relative;
  padding: 2.4rem 2.2rem 2rem;
  background:
    linear-gradient(145deg, #14171C 0%, #1F2A2E 55%, #0B3D38 100%);
  color: #F4F6F8;
  overflow: hidden;
}

.dm-login-brand::after {
  content: "";
  position: absolute;
  inset: 0;
  background:
    radial-gradient(ellipse 70% 50% at 85% 15%, rgba(11,110,99,.35), transparent 60%),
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
  font-size: 2.35rem;
  font-weight: 700;
  letter-spacing: -.04em;
  margin: 0 0 .35rem;
  line-height: 1.05;
}

.dm-login-brand .dm-tagline {
  font-size: .92rem;
  color: rgba(244,246,248,.72);
  max-width: 22rem;
  line-height: 1.5;
  margin: 0 0 2rem;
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
  grid-template-columns: 4.5rem 1fr;
  gap: .75rem;
  align-items: start;
  padding-top: .75rem;
  border-top: 1px solid rgba(255,255,255,.1);
  font-size: .88rem;
  line-height: 1.45;
  color: rgba(244,246,248,.82);
}

.dm-login-points strong {
  font-family: var(--dm-display);
  font-size: .78rem;
  letter-spacing: .06em;
  text-transform: uppercase;
  color: #8FD4CB;
}

.dm-login-form-wrap {
  padding: 1.75rem 0 1rem;
}

.dm-login-form-wrap h2 {
  font-family: var(--dm-display);
  font-size: 1.35rem;
  font-weight: 600;
  margin: 0 0 .25rem;
  color: var(--dm-ink);
}

.dm-login-form-wrap .dm-form-hint {
  color: var(--dm-muted);
  font-size: .88rem;
  margin-bottom: 1.25rem;
}

/* —— Modules hub —— */
.dm-module-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 1px;
  background: var(--dm-line);
  border: 1px solid var(--dm-line);
  margin: 1rem 0 1.5rem;
  animation: dm-rise .55s .08s ease-out both;
}

.dm-module-card {
  background: var(--dm-panel);
  padding: 1.15rem 1.2rem 1.25rem;
  min-height: 8.5rem;
  transition: background .18s ease;
}

.dm-module-card:hover {
  background: var(--dm-accent-soft);
}

.dm-module-idx {
  font-family: var(--dm-display);
  font-size: .72rem;
  font-weight: 600;
  letter-spacing: .12em;
  color: var(--dm-accent);
  margin-bottom: .4rem;
}

.dm-module-card h3 {
  font-family: var(--dm-display);
  font-size: 1.05rem;
  font-weight: 600;
  margin: 0 0 .4rem;
  color: var(--dm-ink);
  letter-spacing: -.02em;
}

.dm-module-card p {
  margin: 0;
  font-size: .84rem;
  line-height: 1.45;
  color: var(--dm-muted);
}

/* —— Section —— */
.dm-section {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 1rem;
  margin: 1.65rem 0 .85rem;
  padding-bottom: .55rem;
  border-bottom: 1px solid var(--dm-line);
}

.dm-section h2 {
  margin: 0;
  font-family: var(--dm-display) !important;
  font-size: 1.2rem !important;
  font-weight: 600 !important;
  letter-spacing: -.02em;
  color: var(--dm-ink) !important;
}

.dm-section span {
  font-size: .78rem;
  color: var(--dm-muted);
  letter-spacing: .04em;
  text-transform: uppercase;
}

/* —— Chips statut (rectangulaires, pas pills) —— */
.dm-chip {
  display: inline-flex;
  align-items: center;
  gap: .35rem;
  padding: .2rem .5rem;
  font-size: .72rem;
  font-weight: 650;
  letter-spacing: .04em;
  text-transform: uppercase;
  border: 1px solid transparent;
  border-radius: 3px;
  line-height: 1.2;
}

.dm-chip.ok { background: var(--dm-ok-soft); color: var(--dm-ok); border-color: #B7D6C7; }
.dm-chip.warn { background: var(--dm-warn-soft); color: var(--dm-warn); border-color: #E5CBA3; }
.dm-chip.danger { background: var(--dm-danger-soft); color: var(--dm-danger); border-color: #E5B8B4; }
.dm-chip.info { background: var(--dm-accent-soft); color: var(--dm-accent-deep); border-color: #B5D4CF; }
.dm-chip.neutral { background: #EEF1F4; color: var(--dm-ink-soft); border-color: var(--dm-line); }

.dm-sidebar-brand {
  padding: .15rem 0 1.1rem;
  border-bottom: 1px solid #2A3038;
  margin-bottom: 1rem;
}

.dm-sidebar-brand .mark {
  font-family: var(--dm-display);
  font-size: 1.15rem;
  font-weight: 700;
  color: #F4F6F8 !important;
  letter-spacing: -.02em;
}

.dm-sidebar-brand .sub {
  margin-top: .2rem;
  font-size: .72rem;
  letter-spacing: .1em;
  text-transform: uppercase;
  color: #8FD4CB !important;
}

.dm-sidebar-user {
  padding: .85rem 0 1rem;
  border-bottom: 1px solid #2A3038;
  margin-bottom: .85rem;
}

.dm-sidebar-user .name {
  font-weight: 600;
  color: #F4F6F8 !important;
  font-size: .95rem;
}

.dm-sidebar-user .role {
  margin-top: .25rem;
  font-size: .72rem;
  letter-spacing: .08em;
  text-transform: uppercase;
  color: #8B949E !important;
}

/* —— Métriques —— */
[data-testid="stMetric"] {
  background: var(--dm-panel);
  border: 1px solid var(--dm-line);
  border-radius: var(--dm-radius);
  padding: .9rem 1rem;
  box-shadow: none;
}

[data-testid="stMetricLabel"] {
  color: var(--dm-muted) !important;
  font-weight: 550 !important;
  font-size: .78rem !important;
  letter-spacing: .03em;
  text-transform: uppercase;
}

[data-testid="stMetricValue"] {
  color: var(--dm-ink) !important;
  font-family: var(--dm-display) !important;
  font-weight: 600 !important;
  font-size: 1.55rem !important;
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
  padding: .65rem 1rem;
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
  min-height: 2.5rem;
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

div[data-testid="stAlert"] {
  border-radius: var(--dm-radius);
  border-left-width: 3px;
}

hr {
  border: none;
  border-top: 1px solid var(--dm-line);
  margin: 1.4rem 0;
}

@keyframes dm-rise {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: translateY(0); }
}

@media (max-width: 960px) {
  .dm-login-shell { grid-template-columns: 1fr; min-height: auto; gap: 1.25rem; }
  .dm-module-grid { grid-template-columns: 1fr; }
}

@media (max-width: 768px) {
  .block-container { padding-left: .85rem; padding-right: .85rem; }
  .dm-hero h1 { font-size: 1.4rem; }
}
</style>
"""


def apply_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, description: str = "") -> None:
    apply_theme()
    desc_html = f"<p>{html.escape(description)}</p>" if description else ""
    st.markdown(
        f"""
        <div class="dm-hero">
          <div class="dm-brand-row">
            <span class="dm-brand-mark">DocuMind</span>
            <span class="dm-brand-sep">/</span>
            <span class="dm-eyebrow">{html.escape(eyebrow)}</span>
          </div>
          <h1>{html.escape(title)}</h1>
          {desc_html}
        </div>
        """,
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
        f"""
        <div class="dm-section">
          <h2>{html.escape(title)}</h2>
          {hint_html}
        </div>
        """,
        f'<div class="dm-section"><h2>{html.escape(title)}</h2>{hint_html}</div>',
        unsafe_allow_html=True,
    )


def status_chip(label: str, kind: str = "neutral") -> str:
    safe_kind = kind if kind in {"ok", "warn", "danger", "info", "neutral"} else "neutral"
    return f'<span class="dm-chip {safe_kind}">{html.escape(label)}</span>'


def render_status_chip(label: str, kind: str = "neutral") -> None:
    st.markdown(status_chip(label, kind), unsafe_allow_html=True)


def module_cards(items: list[dict[str, str]]) -> None:
    cards = "".join(
        f"""
        <div class="dm-module-card">
          <div class="dm-module-idx">{html.escape(it.get('index', ''))}</div>
          <h3>{html.escape(it.get('title', ''))}</h3>
          <p>{html.escape(it.get('blurb', ''))}</p>
        </div>
        """(
            '<div class="dm-module-card">'
            f'<div class="dm-module-idx">{html.escape(it.get("index", ""))}</div>'
            f'<h3>{html.escape(it.get("title", ""))}</h3>'
            f'<p>{html.escape(it.get("blurb", ""))}</p>'
            "</div>"
        )
        for it in items
    )
    st.markdown(f'<div class="dm-module-grid">{cards}</div>', unsafe_allow_html=True)


def login_brand_panel() -> None:
    st.markdown(
        """
        <div class="dm-login-brand">
          <div class="dm-wordmark">DocuMind</div>
          <p class="dm-tagline">
            Contrôle de conformité Procure-to-Pay — extraction documentaire,
            règles métier et validation humaine sur un même poste.
          </p>
          <ul class="dm-login-points">
            <li><strong>Vision</strong><span>OCR dual, classification et extraction structurée sous contraintes Pydantic.</span></li>
            <li><strong>Règles</strong><span>Moteur R1–R9, détection de doublons et scoring anti-fraude explicable.</span></li>
            <li><strong>Audit</strong><span>Journal immuable, HITL et dossiers fournisseurs 360°.</span></li>
          </ul>
        </div>
        """,
        (
            '<div class="dm-login-brand">'
            '<div class="dm-wordmark">DocuMind</div>'
            '<p class="dm-tagline">'
            "Contrôle de conformité Procure-to-Pay — extraction documentaire, "
            "règles métier et validation humaine sur un même poste."
            "</p>"
            '<ul class="dm-login-points">'
            "<li><strong>Vision</strong><span>OCR dual, classification et extraction structurée sous contraintes Pydantic.</span></li>"
            "<li><strong>Règles</strong><span>Moteur R1–R9, détection de doublons et scoring anti-fraude explicable.</span></li>"
            "<li><strong>Audit</strong><span>Journal immuable, HITL et dossiers fournisseurs 360°.</span></li>"
            "</ul>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def sidebar_profile() -> None:
    profile = st.session_state.get("user_profile", {})
    role = st.session_state.get("user_role", "ANALYST")
    name = profile.get("full_name") or profile.get("email") or "Utilisateur"
    with st.sidebar:
        st.markdown(
            """
            <div class="dm-sidebar-brand">
              <div class="mark">DocuMind</div>
              <div class="sub">Conformité Achats</div>
            </div>
            """,
            '<div class="dm-sidebar-brand"><div class="mark">DocuMind</div><div class="sub">Conformité Achats</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="dm-sidebar-user">
              <div class="name">{html.escape(str(name))}</div>
              <div class="role">{html.escape(str(role))}</div>
            </div>
            """,
            f'<div class="dm-sidebar-user"><div class="name">{html.escape(str(name))}</div><div class="role">{html.escape(str(role))}</div></div>',
            unsafe_allow_html=True,
        )
        if st.button("Se déconnecter", use_container_width=True, key="dm_logout"):
            for key in (
                "jwt_token",
                "user_role",
                "user_profile",
                "selected_doc_id",
                "selected_supplier_key",
                "rag_chat_history",
            ):
                st.session_state.pop(key, None)
            st.rerun()


def style_plotly(fig, height: Optional[int] = None):
    """Applique le layout institutionnel à une figure Plotly."""
    layout = dict(PLOTLY_LAYOUT)
    if height is not None:
        layout["height"] = height
    fig.update_layout(**layout)
    fig.update_xaxes(gridcolor="rgba(208,213,220,.55)", zerolinecolor="rgba(208,213,220,.8)")
    fig.update_yaxes(gridcolor="rgba(208,213,220,.55)", zerolinecolor="rgba(208,213,220,.8)")
    return fig
