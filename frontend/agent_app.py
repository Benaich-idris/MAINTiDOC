"""MAINTiDOC — redesigned Streamlit frontend.

Run API:
    poetry run uvicorn backend.api.document_ask_main:app --host 127.0.0.1 --port 8000
Run UI:
    poetry run streamlit run frontend/agent_app.py

Preserves the Step 79 endpoints and contract.
"""

import html
import os
import re

import requests
import streamlit as st

API_URL = os.getenv("MAINTIDOC_API_URL", "http://127.0.0.1:8000").rstrip("/")
ASK_TIMEOUT = 600
INDEX_TIMEOUT = 1800
MAX_PDF_BYTES = 25 * 1024 * 1024
DOCUMENT_ID_RE = re.compile(r"^[a-f0-9]{64}$")
IMAGE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,200}$")

st.set_page_config(
    page_title="MAINTiDOC | Industrial Intelligence",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --md-bg:#0c121b; --md-panel:#151e2b; --md-border:#2a3849; --md-text:#e8f0fa; --md-muted:#95a7ba; --md-accent:#3fe0bf; }
html, body, [class*="css"], [data-testid="stAppViewContainer"] { font-family:'DM Sans',sans-serif; }
[data-testid="stAppViewContainer"] { background:var(--md-bg); color:var(--md-text); }
[data-testid="stHeader"] { background:rgba(12,18,27,.86); }
[data-testid="stSidebar"] { background:#101927; border-right:1px solid #2a3849; }
[data-testid="stSidebar"] * { color:var(--md-text); }
.block-container { padding-top:2.2rem; padding-bottom:5rem; max-width:1240px; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif; letter-spacing:-.03em; }
h1 { color:#f7fbff !important; }
h2,h3 { color:#e9f3fb !important; }
p,li,[data-testid="stMarkdownContainer"] { line-height:1.65; }
.md-eyebrow { font-size:.75rem; letter-spacing:.15em; text-transform:uppercase; color:var(--md-accent); font-weight:700; margin-bottom:10px; }
.md-brand { font:700 1.35rem 'Space Grotesk',sans-serif; letter-spacing:-.04em; color:#eef7ff; }
.md-mark { color:var(--md-accent); margin-right:.3rem; }
.md-brand-sub { color:#8fa4b8; font-size:.78rem; margin:.3rem 0 1.1rem; }
.md-hero { background:linear-gradient(115deg,#192d3b 0%,#142330 55%,#182035 100%); border:1px solid #315162; border-radius:20px; padding:30px 34px 27px; margin-bottom:23px; box-shadow:0 10px 40px rgba(0,0,0,.11); }
.md-hero h1 { font-size:2.35rem; margin:0 0 7px; }
.md-hero p { color:#a9becf; font-size:1rem; margin:0; max-width:760px; }
.md-pill { display:inline-block; color:#89f1da; background:rgba(63,224,191,.1); border:1px solid rgba(63,224,191,.27); border-radius:100px; font-size:.75rem; font-weight:700; padding:5px 10px; margin-bottom:12px; }
.md-label { color:#a3b8cc; font-size:.78rem; text-transform:uppercase; letter-spacing:.09em; font-weight:700; margin-bottom:7px; }
.md-card { border:1px solid #293e4f; border-radius:14px; background:#152131; padding:18px 20px; margin:10px 0; }
.md-card strong { color:#f5faff; }
.md-small { color:#9cb0c4; font-size:.84rem; }
.md-state-ok { color:#78efcb; font-weight:700; }
.md-state-warn { color:#ffcb82; font-weight:700; }
.md-source-id { display:inline-block; font-weight:700; color:#78e4ce; background:#183a3b; border:1px solid #24595a; border-radius:7px; padding:3px 8px; font-size:.78rem; margin-right:.4rem; }
.md-caption { color:#9fb1c5; font-size:.8rem; }
[data-testid="stChatMessage"] { background:#131f2d !important; border:1px solid #283a4b; border-radius:16px; padding:1rem 1.2rem; margin:12px 0; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p { margin-bottom:.6rem; }
[data-testid="stFileUploader"] { border-radius:12px; }
[data-testid="stFileUploaderDropzone"] { background:#142231; border:1px dashed #416073; border-radius:12px; }
[data-testid="stExpander"] { border:1px solid #2b3e4d; background:#14202e; border-radius:12px; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color:#293c4b !important; border-radius:14px !important; }
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] { background:#36d8b5 !important; color:#08231f !important; border:0; font-weight:750; border-radius:10px; }
.stButton > button[kind="secondary"], button[data-testid="stBaseButton-secondary"] { border-color:#375064; border-radius:10px; }
[data-testid="stChatInput"] { border:1px solid #3f6574; border-radius:14px; background:#182634; }
/* High-contrast interactive controls across Streamlit versions */
.stButton > button[kind="secondary"],
button[data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background:#1c3040 !important;
    color:#eaf6ff !important;
    border:1px solid #456174 !important;
    border-radius:11px !important;
    min-height:46px;
    font-weight:650 !important;
    box-shadow:none !important;
}
.stButton > button[kind="secondary"] p,
.stButton > button[kind="secondary"] span,
button[data-testid="stBaseButton-secondary"] p,
button[data-testid="stBaseButton-secondary"] span {
    color:#eaf6ff !important;
    opacity:1 !important;
}
.stButton > button[kind="secondary"]:hover,
button[data-testid="stBaseButton-secondary"]:hover {
    background:#254658 !important;
    border-color:#3fe0bf !important;
    color:#ffffff !important;
}
.stButton > button[kind="secondary"]:focus-visible,
button[data-testid="stBaseButton-secondary"]:focus-visible {
    outline:2px solid #3fe0bf !important;
    outline-offset:2px;
}
.stButton > button[kind="primary"] p,
button[data-testid="stBaseButton-primary"] p {
    color:#08231f !important;
    font-weight:750 !important;
}
/* Make long example prompts readable rather than vanishing on narrow cards */
[data-testid="stMain"] .stButton button {
    white-space:normal !important;
    height:auto !important;
    min-height:52px;
    padding:10px 14px;
    line-height:1.35;
}
[data-testid="stMain"] .stButton button p {
    white-space:normal !important;
    overflow:visible !important;
    text-overflow:clip !important;
    word-break:normal;
    line-height:1.35;
}
/* Preserve legibility of the bottom chat bar, even with a light browser theme */
[data-testid="stChatInput"] textarea {
    color:#eaf6ff !important;
    -webkit-text-fill-color:#eaf6ff !important;
}
[data-testid="stChatInput"] textarea::placeholder {
    color:#aabed0 !important;
    -webkit-text-fill-color:#aabed0 !important;
    opacity:1;
}
[data-testid="stChatInput"] button {
    color:#eaf6ff !important;
}
/* High-contrast dark surfaces for text inputs, selectboxes & uploaded file chips */
[data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stTextInput"] [data-baseweb="base-input"] {
    background-color:#182634 !important;
    border-color:#3f6574 !important;
    color:#eef7ff !important;
}
[data-testid="stTextInput"] input {
    background-color:#182634 !important;
    color:#eef7ff !important;
    -webkit-text-fill-color:#eef7ff !important;
    caret-color:#3fe0bf !important;
}
[data-testid="stTextInput"] input::placeholder {
    color:#95a7ba !important;
    -webkit-text-fill-color:#95a7ba !important;
    opacity:1 !important;
}
[data-testid="stTextInput"] [data-testid="InputInstructions"] {
    color:#95a7ba !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stSelectbox"] [data-baseweb="select"] div,
[data-testid="stSelectbox"] [data-baseweb="select"] input {
    background-color:#182634 !important;
    border-color:#3f6574 !important;
    color:#eef7ff !important;
    -webkit-text-fill-color:#eef7ff !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] span,
[data-testid="stSelectbox"] [data-baseweb="select"] svg {
    color:#eef7ff !important;
    fill:#eef7ff !important;
}
[data-testid="stFileUploaderFile"],
[data-testid="stFileUploaderFile"] > div,
[data-testid="stFileUploader"] section + div div[role="listitem"],
[data-testid="stFileUploader"] section + div div[role="listitem"] > div {
    background-color:#1c3040 !important;
    border-color:#3f6574 !important;
    border-radius:10px !important;
    color:#eef7ff !important;
}
[data-testid="stFileUploaderFile"] *,
[data-testid="stFileUploaderFileName"],
[data-testid="stFileUploader"] small {
    color:#eef7ff !important;
}
[data-testid="stSidebar"] [data-testid="stAlert"] p {
    color:#f0f6ff !important;
}
[data-testid="stMetricValue"] { color:#d8fff3; }
[data-testid="stCaptionContainer"], .stCaption { color:#9cafc2 !important; }
hr { border-color:#293847; }

/* ===== MAINTiDOC v2 — unified accessible DARK surfaces ===== */
:root {
  color-scheme: dark;
  --md-bg:#0c121b;
  --md-panel:#152232;
  --md-border:#3b566b;
  --md-text:#f0f6ff;
  --md-muted:#bed0e1;
  --md-accent:#43e0c1;
}
html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"],
[data-testid="stMain"], [data-testid="stMainBlockContainer"] {
  background-color:#0c121b !important;
  color:#f0f6ff !important;
}
[data-testid="stHeader"], [data-testid="stToolbar"] {
  background-color:#0c121b !important;
  color:#f0f6ff !important;
}
[data-testid="stSidebar"], [data-testid="stSidebarContent"] {
  background:#101927 !important;
  color:#f0f6ff !important;
}
/* Every native Streamlit text surface: messages, captions, radio, labels */
[data-testid="stMain"] p,
[data-testid="stMain"] li,
[data-testid="stMain"] label,
[data-testid="stMain"] [data-testid="stMarkdownContainer"],
[data-testid="stMain"] [data-testid="stText"],
[data-testid="stMain"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
  color:#f0f6ff !important;
}
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stMain"] [data-testid="stCaptionContainer"] p {
  color:#bed0e1 !important;
  opacity:1 !important;
}
/* Chat conversation and user-input text */
[data-testid="stChatMessage"] {
  background:#162536 !important;
  border:1px solid #3a536a !important;
  color:#f0f6ff !important;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] strong,
[data-testid="stChatMessage"] span,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
  color:#f0f6ff !important;
  opacity:1 !important;
}
[data-testid="stChatMessage"] [data-testid="stCaptionContainer"] p {
  color:#bdd3e5 !important;
}
/* Loading state text was almost black in the previous screenshot */
[data-testid="stSpinner"] *,
[data-testid="stStatusWidget"] *,
.stSpinner *, [data-testid="stChatMessage"] [data-testid="stSpinner"] * {
  color:#bfeee5 !important;
  opacity:1 !important;
}
/* Bottom chat area: remove white horizontal strip */
[data-testid="stBottom"],
[data-testid="stBottomBlockContainer"],
[data-testid="stBottom"] > div,
[data-testid="stChatInputContainer"] {
  background:#0c121b !important;
  color:#f0f6ff !important;
}
[data-testid="stChatInput"],
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] textarea {
  background:#1a2a3b !important;
  border-color:#466478 !important;
  color:#f0f6ff !important;
  -webkit-text-fill-color:#f0f6ff !important;
}
[data-testid="stChatInput"] textarea::placeholder {
  color:#c1d3e3 !important;
  -webkit-text-fill-color:#c1d3e3 !important;
  opacity:1 !important;
}
[data-testid="stChatInput"] button,
[data-testid="stChatInput"] svg { color:#43e0c1 !important; fill:none; }
/* Selectboxes, radio groups, text inputs, uploader */
[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-baseweb="textarea"] > div,
[data-testid="stFileUploaderDropzone"],
[data-testid="stFileUploader"] section {
  background:#1a2a3b !important;
  border-color:#466478 !important;
  color:#f0f6ff !important;
}
[data-baseweb="select"] *,
[data-baseweb="input"] *,
[data-testid="stFileUploader"] *,
[data-testid="stRadio"] *,
[data-testid="stSelectbox"] *,
[data-testid="stFileUploaderDropzone"] * {
  color:#f0f6ff !important;
}
[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"],
[role="option"] {
  background:#1b2d3e !important;
  color:#f0f6ff !important;
}
[data-baseweb="popover"] *, [role="option"] * {
  color:#f0f6ff !important;
}
/* Use consistent dark controls, with readable primary actions */
.stButton > button,
[data-testid="stBaseButton-secondary"] {
  background:#1d3346 !important;
  border:1px solid #49657a !important;
  color:#f0f6ff !important;
  min-height:46px;
  border-radius:11px;
}
.stButton > button *,
[data-testid="stBaseButton-secondary"] * {
  color:#f0f6ff !important;
  opacity:1 !important;
}
.stButton > button:hover {
  background:#27495a !important;
  border-color:#43e0c1 !important;
}
.stButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
  background:#43e0c1 !important;
  border:1px solid #43e0c1 !important;
  color:#07241f !important;
}
.stButton > button[kind="primary"] *,
button[data-testid="stBaseButton-primary"] * {
  color:#07241f !important;
}
.stButton > button:focus-visible {
  outline:2px solid #43e0c1 !important;
  outline-offset:2px;
}
/* Expanders and loading panels */
[data-testid="stExpander"],
[data-testid="stExpander"] details,
[data-testid="stExpander"] summary {
  background:#172738 !important;
  border-color:#3a536a !important;
  color:#f0f6ff !important;
}
[data-testid="stExpander"] * { color:#f0f6ff !important; }
[data-testid="stMetric"], [data-testid="stMetric"] * { color:#f0f6ff !important; }
[data-testid="stMetricLabel"] * { color:#bfd2e4 !important; }
/* Info/warning/error banners keep their semantics and remain legible */
[data-testid="stAlert"] { border-radius:12px !important; }
[data-testid="stAlert"] p { color:#e8f5ff !important; }
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
  color:#e8f5ff !important;
}
/* Avoid low-contrast browser-native automatic white fields */
input, textarea { caret-color:#43e0c1; }
hr { border-color:#385268 !important; }

/* ===== DOCUMENT WORKSPACE: contrast repair for native BaseWeb widgets ===== */
/* Streamlit's upload widget has nested wrappers that default to white in some themes */
[data-testid="stFileUploader"],
[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"],
[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
[data-testid="stFileUploader"] [data-testid="stFileUploaderFileData"],
[data-testid="stFileUploader"] [data-testid="stFileUploaderFileName"],
[data-testid="stFileUploader"] [data-testid="stFileUploaderFileSize"],
[data-testid="stFileUploader"] [data-testid="stFileUploaderFileErrorMessage"] {
    background-color:#182b3b !important;
    color:#eff7ff !important;
    border-color:#466579 !important;
}
[data-testid="stFileUploader"] *,
[data-testid="stFileUploader"] p,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] button,
[data-testid="stFileUploader"] svg {
    color:#eff7ff !important;
    -webkit-text-fill-color:#eff7ff !important;
    opacity:1 !important;
}
[data-testid="stFileUploader"] button {
    background:#274357 !important;
    border:1px solid #5a7a90 !important;
    border-radius:9px;
}
[data-testid="stFileUploader"] button:hover {
    background:#32546b !important;
    border-color:#43e0c1 !important;
}
[data-testid="stFileUploader"] button:disabled { opacity:.65 !important; }
/* Dropdown's outer/inner shells, placeholder, selected label and icon */
[data-testid="stSelectbox"] [data-baseweb="select"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stSelectbox"] [data-baseweb="select"] [role="combobox"],
[data-testid="stSelectbox"] [data-baseweb="select"] input,
[data-testid="stSelectbox"] [data-baseweb="select"] span {
    background-color:#1b3042 !important;
    color:#eff7ff !important;
    -webkit-text-fill-color:#eff7ff !important;
    border-color:#55758c !important;
    opacity:1 !important;
}
[data-testid="stSelectbox"] svg { fill:#d9efff !important; color:#d9efff !important; }
[data-baseweb="popover"], [data-baseweb="popover"] ul,
[data-baseweb="popover"] [role="listbox"],
[data-baseweb="popover"] [role="option"],
[role="listbox"], [role="option"] {
    background:#1b3042 !important;
    color:#eff7ff !important;
}
[role="option"]:hover, [role="option"][aria-selected="true"] {
    background:#2d5263 !important;
}
/* Document status and metric text, including the label/value pair */
[data-testid="stMetricLabel"] *,
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] *,
[data-testid="stMetricDelta"] * {
    color:#eff7ff !important;
    -webkit-text-fill-color:#eff7ff !important;
    opacity:1 !important;
}
[data-testid="stMetricLabel"] * { color:#bfd6e9 !important; }
/* Alerts: dark semantic surfaces instead of pale grey/white blocks */
[data-testid="stAlert"] {
    background:#1d3342 !important;
    border:1px solid #436176 !important;
    color:#f0f6ff !important;
}
[data-testid="stAlert"] *, [data-testid="stAlert"] p,
[data-testid="stAlert"] svg { color:#e6f6ff !important; opacity:1 !important; }
/* Keep active upload/index buttons legible. Native busy overlay is not disabled via CSS. */
[data-testid="stSidebar"] .stButton button:disabled {
    background:#203747 !important;
    color:#acc6d8 !important;
}
[data-testid="stSidebar"] .stButton button:disabled * { color:#acc6d8 !important; }



/* ===== v3: stubborn light native widgets (uploader, dropdown, alerts) ===== */
/* Native Streamlit/Emotion uploader file row and its embedded tile. */
[data-testid="stFileUploader"] :is(
  [data-testid="stFileUploaderFile"],
  [data-testid="stFileUploaderFileData"],
  [data-testid="stFileUploaderFileName"],
  [data-testid="stFileUploaderFileSize"],
  [data-testid="stFileUploaderDropzone"],
  section,
  ul,
  li
),
[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] > div,
[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] > div > div,
[data-testid="stFileUploader"] [data-testid="stFileUploaderFileData"] > div {
  background: #1b2e40 !important;
  background-color: #1b2e40 !important;
  border-color: #55768a !important;
  color: #f2f8ff !important;
}
[data-testid="stFileUploader"] :is(span, small, p, label, strong, div[data-testid="stFileUploaderFileName"], div[data-testid="stFileUploaderFileSize"]) {
  color: #f2f8ff !important;
  -webkit-text-fill-color: #f2f8ff !important;
  opacity: 1 !important;
}
[data-testid="stFileUploader"] [data-testid="stFileUploaderFileSize"],
[data-testid="stFileUploader"] small { color: #bfd3e4 !important; -webkit-text-fill-color:#bfd3e4 !important; }
/* Icon buttons inside uploaded-file tiles; do not give them light backgrounds. */
[data-testid="stFileUploader"] :is(button, [role="button"]) {
  background: #2a4659 !important;
  border-color: #56778c !important;
  color: #f2f8ff !important;
}
[data-testid="stFileUploader"] svg { color:#e4f4ff !important; fill:currentColor !important; }
/* BaseWeb select wrappers: the actual white face is often a nested anonymous div. */
[data-testid="stSelectbox"] [data-baseweb="select"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stSelectbox"] [data-baseweb="select"] > div > div,
[data-testid="stSelectbox"] [data-baseweb="select"] [role="combobox"],
[data-testid="stSelectbox"] [data-baseweb="select"] [role="combobox"] > div,
[data-testid="stSelectbox"] [data-baseweb="select"] [role="combobox"] > div > div {
  background: #1b3042 !important;
  background-color: #1b3042 !important;
  border-color: #54748b !important;
  color: #f2f8ff !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] :is(span, input, div[aria-selected], div[aria-label]),
[data-testid="stSelectbox"] [role="combobox"] * {
  color:#f2f8ff !important;
  -webkit-text-fill-color:#f2f8ff !important;
  opacity:1 !important;
}
[data-testid="stSelectbox"] [role="combobox"] svg { fill:#e4f5ff !important; color:#e4f5ff !important; }
/* Dropdown portal, including BaseWeb popup rendered outside the sidebar. */
[data-baseweb="popover"] > div,
[data-baseweb="popover"] [data-baseweb="menu"],
[data-baseweb="popover"] [role="option"],
[role="listbox"] > li {
  background-color:#1b3042 !important;
  color:#f2f8ff !important;
}
/* Alerts use nested BaseWeb wrappers which can keep a pale surface. */
[data-testid="stAlert"],
[data-testid="stAlert"] > div,
[data-testid="stAlert"] [data-baseweb="notification"],
[data-testid="stAlert"] [data-baseweb="notification"] > div,
[data-baseweb="notification"] {
  background-color:#1b3445 !important;
  border-color:#4f7188 !important;
  color:#f2f8ff !important;
}
[data-testid="stAlert"] :is(p, span, div, svg) {
  color:#f2f8ff !important;
  -webkit-text-fill-color:#f2f8ff !important;
}
/* Our own notices are consistent even when Streamlit changes its alert markup. */
.md-notice { border-radius:12px; padding:13px 15px; margin:10px 0 17px;
  background:#1b3445; color:#f2f8ff; border:1px solid #4f7188;
  font-size:.9rem; line-height:1.5; }
.md-notice--error { background:#352532; border-color:#9f6578; color:#ffe9ef; }
.md-notice--warn { background:#352f22; border-color:#8d7343; color:#ffeac4; }
.md-notice--info { background:#173344; border-color:#42758e; color:#e5f6ff; }
.md-notice strong { color:inherit !important; }

@media(max-width:760px) { .md-hero { padding:20px; } .md-hero h1 { font-size:1.7rem; } .block-container { padding-top:1rem; } }
</style>
""",
    unsafe_allow_html=True,
)

for key, default in {
    "chat_histories": {},
    "uploaded_documents": {},
    "active_document_id": None,
    "source_mode": "Manufacturer knowledge base",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def safe(text):
    return html.escape(str(text), quote=True)


def dark_notice(message, kind="info"):
    """Render consistently dark accessible notices without native light overlays."""
    kind = kind if kind in {"info", "warn", "error"} else "info"
    st.markdown(
        f'<div class="md-notice md-notice--{kind}" role="status">{safe(message)}</div>',
        unsafe_allow_html=True,
    )


def api_json(method, path, *, timeout=30, **kwargs):
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=timeout, **kwargs)
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not reach MAINTiDOC API: {exc}") from exc
    if not response.ok:
        try:
            detail = response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        raise RuntimeError(f"API {response.status_code}: {detail or response.text[:250]}")
    try:
        return response.json()
    except ValueError as exc:
        raise RuntimeError("API returned invalid JSON") from exc


def upload_document(file):
    return api_json(
        "POST", "/documents/upload", timeout=120,
        files={"file": (file.name, file.getvalue(), "application/pdf")},
    )


def index_document(document_id):
    return api_json("POST", f"/documents/{document_id}/index", timeout=INDEX_TIMEOUT)


def refresh_document(document_id):
    data = api_json("GET", f"/documents/{document_id}")
    st.session_state.uploaded_documents[document_id] = data
    return data


def ask_agent(question, mode, document_id):
    if mode == "Uploaded PDF":
        if not document_id or not DOCUMENT_ID_RE.fullmatch(document_id):
            raise RuntimeError("Select an uploaded PDF before asking questions.")
        return api_json("POST", f"/documents/{document_id}/ask",
                        json={"question": question}, timeout=ASK_TIMEOUT)
    return api_json("POST", "/agent/ask", json={"question": question}, timeout=ASK_TIMEOUT)


def analyze_equipment_photo(photo_file, question, mode, document_id):
    data = {"question": (question or "").strip()}
    if mode == "Uploaded PDF":
        if not document_id or not DOCUMENT_ID_RE.fullmatch(document_id):
            raise RuntimeError("Select an indexed uploaded PDF before analyzing a photo.")
        data["document_id"] = document_id
    mime_type = photo_file.type or "image/jpeg"
    return api_json(
        "POST",
        "/agent/analyze-image",
        timeout=ASK_TIMEOUT,
        files={"file": (photo_file.name, photo_file.getvalue(), mime_type)},
        data=data,
    )


@st.cache_data(ttl=600, show_spinner=False)
def get_image(image_id):
    if not IMAGE_ID_RE.fullmatch(image_id):
        raise ValueError("Invalid image ID")
    try:
        resp = requests.get(f"{API_URL}/agent/images/{image_id}", timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Image unavailable: {exc}") from exc
    if not resp.headers.get("Content-Type", "").lower().startswith("image/"):
        raise RuntimeError("Image endpoint returned unexpected content")
    if len(resp.content) > 15 * 1024 * 1024:
        raise RuntimeError("Image exceeds display limit")
    return resp.content


def response_status(result):
    status = result.get("status")
    if status in {"success", "needs_clarification", "unsupported_question",
                  "insufficient_evidence", "validation_failed", "citation_validation_failed"}:
        return status
    if result.get("citation_validated"):
        return "success"
    answer = str(result.get("answer", "")).casefold()
    if not (result.get("sources") or result.get("citations")) and "is not the manufacturer specified in your question" in answer:
        return "unsupported_question"
    return "validation_failed"


def show_gallery(sources):
    images = [s for s in sources if s.get("type") == "image" and s.get("image_id")]
    if not images:
        return
    st.markdown("#### Visual evidence")
    st.caption("Extracted diagrams and photographs ranked by CLIP. Descriptions are AI-generated.")
    cols = st.columns(min(3, len(images)), gap="medium")
    for idx, source in enumerate(images):
        with cols[idx % len(cols)]:
            with st.container(border=True):
                try:
                    st.image(get_image(source["image_id"]), use_container_width=True)
                except (RuntimeError, ValueError) as exc:
                    st.warning("Image preview unavailable")
                    st.caption(str(exc))
                st.markdown(f"**{safe(source.get('id', 'Image'))} · PDF page {safe(source.get('page', '?'))}**")
                st.caption(source.get("file_name", "Manual"))
                score = source.get("score")
                if score is not None:
                    st.caption(f"CLIP similarity: {float(score):.3f}")


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Evidence & references · {len(sources)}", expanded=False):
        for i, source in enumerate(sources):
            identifier = source.get("id", "?")
            filename = source.get("file_name", "Unknown manual")
            page = source.get("page", "?")
            kind = source.get("knowledge_source", "")
            label = ("Human-approved record" if kind == "verified_troubleshooting" else
                     "Visual reference · AI-described" if source.get("type") == "image" else
                     "Retrieved manual passage")
            st.markdown(
                f'<div class="md-card"><span class="md-source-id">{safe(identifier)}</span>'
                f'<strong>{safe(filename)}</strong><br><span class="md-small">PDF page '
                f'{safe(page)} · {safe(label)}</span></div>', unsafe_allow_html=True,
            )
            if source.get("record_id"):
                st.caption(f"Reviewed record: {source['record_id']}")
            if source.get("score") is not None:
                st.caption(f"Retrieval similarity: {float(source['score']):.4f}")


def show_vision_analysis(vision):
    if not vision:
        return
    with st.expander("Visual inspection (VLM)", expanded=False):
        c1, c2, c3 = st.columns(3)
        c1.caption(f"**Equipment:** {vision.get('equipment_type') or 'Unclear'}")
        c2.caption(f"**Manufacturer:** {vision.get('manufacturer') or 'Not readable'}")
        c3.caption(f"**Confidence:** {vision.get('confidence', 'low')}")
        if vision.get("model_or_tag"):
            st.caption(f"**Model / Tag:** {vision['model_or_tag']}")
        if vision.get("summary"):
            st.write(vision["summary"])
        if vision.get("visible_anomalies"):
            st.markdown("**Observed signs:** " + ", ".join(vision["visible_anomalies"]))
        if vision.get("readable_text"):
            st.caption("Readable labels (untrusted): " + " | ".join(vision["readable_text"]))


def show_result(result):
    status = response_status(result)
    answer = str(result.get("answer") or "No answer returned.")
    st.markdown(answer)
    show_vision_analysis(result.get("vision_analysis"))

    uncertainties = result.get("uncertainties") or []
    if uncertainties:
        with st.expander(f"Uncertainties & verification notes · {len(uncertainties)}", expanded=(status == "needs_clarification")):
            for item in uncertainties:
                st.write(f"- {item}")

    clarifications = result.get("clarification_questions") or []
    if status == "needs_clarification":
        st.warning("Clarification requested before citing a specific maintenance procedure.")
        for q in clarifications:
            st.markdown(f"- {q}")
        return
    if clarifications:
        with st.expander("Follow-up questions to narrow the diagnosis", expanded=False):
            for q in clarifications:
                st.write(f"- {q}")

    if status == "unsupported_question":
        st.info("This request falls outside the selected manual. Switch documents or ask about the active PDF.")
        return
    if status == "insufficient_evidence":
        st.info("The selected manual does not provide enough evidence for a supported answer.")
        return
    mode_labels = {
        "text": "Text search",
        "image": "Visual search",
        "both": "Multimodal search",
        "multimodal_photo": "Photo + Multimodal RAG",
        "vision_only": "VLM inspection",
    }
    route = result.get("route")
    col1, col2 = st.columns([1, 2])
    with col1:
        st.caption(f"◈ {mode_labels.get(route, 'Document search')}")
    with col2:
        if status == "success" and result.get("citation_validated"):
            st.caption("✓ Source identifiers validated · not independent factual verification")
        else:
            st.warning("Citation or evidence validation did not pass.")
    errors = result.get("citation_errors") or []
    if errors and status != "success":
        with st.expander("Validation details"):
            for error in errors:
                st.write(error)
    sources = result.get("sources") or result.get("citations") or []
    if status == "success" and result.get("citation_validated"):
        show_gallery(sources)
    show_sources(sources)


with st.sidebar:
    st.markdown('<div class="md-brand"><span class="md-mark">◈</span> MAINTiDOC</div>'
                '<div class="md-brand-sub">Industrial maintenance intelligence</div>',
                unsafe_allow_html=True)
    try:
        health = api_json("GET", "/agent/health", timeout=5)
        st.markdown('<div class="md-card"><span class="md-state-ok">● System connected</span>'
                    '<div class="md-small">API online · Local inference</div></div>',
                    unsafe_allow_html=True)
    except RuntimeError:
        dark_notice("API offline. Start FastAPI to continue.", "error")

    mode = st.radio("Workspace", ["Manufacturer knowledge base", "Uploaded PDF"], key="source_mode")
    selected_id = None
    if mode == "Uploaded PDF":
        st.divider()
        st.markdown('<div class="md-label">Document library</div>', unsafe_allow_html=True)
        upload = st.file_uploader("Upload maintenance manual", type=["pdf"], key="pdf_upload",
                                  help="PDF, maximum 25 MB and 200 pages")
        if upload is not None:
            st.caption(f"{upload.name} · {len(upload.getvalue()) / 1024**2:.1f} MB")
            if st.button("Add to library", type="primary", use_container_width=True):
                if len(upload.getvalue()) > MAX_PDF_BYTES:
                    st.error("Maximum PDF size is 25 MB.")
                else:
                    try:
                        with st.spinner("Validating document..."):
                            doc = upload_document(upload)
                        selected_id = doc["document_id"]
                        st.session_state.uploaded_documents[selected_id] = doc
                        st.session_state.active_document_id = selected_id
                        st.rerun()
                    except RuntimeError as exc:
                        st.error(str(exc))
        docs = st.session_state.uploaded_documents
        if docs:
            ids = list(docs)
            current = st.session_state.active_document_id
            selected_id = st.selectbox(
                "Active document", ids,
                index=ids.index(current) if current in ids else 0,
                format_func=lambda x: f"{docs[x].get('file_name', 'Manual')} · {x[:8]}",
            )
            st.session_state.active_document_id = selected_id
            doc = docs[selected_id]
            ready = bool(doc.get("indexed"))
            st.markdown(
                f'<div class="md-card"><div class="md-small">Current document</div>'
                f'<strong>{safe(doc.get("file_name", "PDF"))}</strong><br>'
                f'<span class="md-small">{safe(doc.get("page_count", "?"))} pages · '
                f'{safe(doc.get("status", "unknown"))}</span><br>'
                f'<span class="{"md-state-ok" if ready else "md-state-warn"}">'
                f'{"● Ready for questions" if ready else "● Index required"}</span></div>',
                unsafe_allow_html=True,
            )
            if not ready:
                if st.button("Build document index", type="primary", use_container_width=True):
                    try:
                        with st.spinner("Indexing text, images and descriptions..."):
                            indexed = index_document(selected_id)
                        docs[selected_id] = indexed
                        st.rerun()
                    except RuntimeError as exc:
                        st.error(str(exc))
                        dark_notice("Check the API logs before retrying indexing.", "info")
            if st.button("Refresh status", use_container_width=True):
                try:
                    refresh_document(selected_id)
                    st.rerun()
                except RuntimeError as exc:
                    st.error(str(exc))
        else:
            st.caption("Upload a manual to create a document workspace.")
    else:
        st.caption("Existing Grundfos and ABB manufacturer evidence, including reviewed troubleshooting records.")

    st.divider()
    history_key = "manufacturer" if mode != "Uploaded PDF" else f"uploaded:{selected_id}"
    history = st.session_state.chat_histories.setdefault(history_key, [])
    if st.button("Clear conversation", use_container_width=True):
        history.clear()
        st.rerun()
    st.caption("Maintenance guidance must be checked against the original manual.")


if mode == "Uploaded PDF":
    doc = st.session_state.uploaded_documents.get(selected_id, {}) if selected_id else {}
    hero_title = "Talk to your manual."
    hero_description = "Ask about installation, troubleshooting, operating procedures, or find a technical diagram — with document-specific evidence."
    hero_pill = "DOCUMENT WORKSPACE"
else:
    doc = {}
    hero_title = "Maintenance knowledge, on demand."
    hero_description = "Search manufacturer manuals and human-reviewed troubleshooting records, with clear evidence and technical visuals."
    hero_pill = "MANUFACTURER KNOWLEDGE BASE"

st.markdown(
    f'<div class="md-hero"><div class="md-pill">{safe(hero_pill)}</div>'
    f'<h1>{safe(hero_title)}</h1><p>{safe(hero_description)}</p></div>',
    unsafe_allow_html=True,
)

if mode == "Uploaded PDF":
    if selected_id:
        c1, c2, c3 = st.columns(3)
        c1.metric("Active document", doc.get("file_name", "Manual"))
        c2.metric("Pages", doc.get("page_count", "?"))
        c3.metric("Index status", "Ready" if doc.get("indexed") else "Not indexed")
    else:
        dark_notice("Upload a maintenance PDF from the sidebar to begin.", "info")

can_ask = mode != "Uploaded PDF" or bool(selected_id and doc.get("indexed"))
if not can_ask and selected_id:
    dark_notice("Index the selected PDF in the sidebar before asking questions.", "warn")

st.markdown("### Assistant")
if not history and can_ask:
    st.caption("Start with one of these questions, or write your own below.")
    if mode == "Uploaded PDF":
        examples = [
            "Summarize the key installation precautions in this manual.",
            "What operating and cooling requirements are documented?",
            "Show me a technical diagram from this manual.",
        ]
    else:
        examples = [
            "What causes excessive vibration in an ABB electric motor?",
            "What are possible causes when a Grundfos CR pump does not run?",
            "Show me a Grundfos pump installation diagram.",
        ]
    if mode == "Uploaded PDF":
        example_labels = [
            "Installation precautions",
            "Operating & cooling requirements",
            "Find technical diagrams",
        ]
    else:
        example_labels = [
            "ABB motor vibration",
            "Grundfos pump not running",
            "Pump installation diagrams",
        ]
    cards = st.columns(3, gap="small")
    for i, sample in enumerate(examples):
        with cards[i]:
            if st.button(example_labels[i], key=f"example_{mode}_{i}",
                         help=sample, use_container_width=True):
                st.session_state.pending_question = sample
                st.rerun()

for message in history:
    with st.chat_message(message["role"], avatar="🧑‍🔧" if message["role"] == "user" else "⚙️"):
        if message["role"] == "user":
            if message.get("image_bytes"):
                st.image(message["image_bytes"], width=320, caption=message.get("image_name") or "Uploaded photo")
            st.markdown(message["content"])
        else:
            show_result(message["result"])

with st.expander("📷 Analyze an equipment photograph (V2 multimodal)", expanded=False):
    photo_file = st.file_uploader(
        "Upload a photo of an equipment, nameplate, or fault",
        type=["png", "jpg", "jpeg", "webp"],
        key=f"equipment_photo_{history_key}",
        help="PNG, JPG, or WEBP up to 10 MB. Analyzed locally by Qwen2.5-VL before RAG retrieval.",
    )
    photo_question = st.text_input(
        "Optional question about this photo",
        placeholder="e.g., What causes this leak around the shaft seal?",
        key=f"equipment_photo_question_{history_key}",
        disabled=not can_ask,
    )
    if st.button(
        "Analyze photo with VLM + RAG",
        type="primary",
        disabled=(photo_file is None or not can_ask),
        key=f"analyze_photo_btn_{history_key}",
    ):
        photo_bytes = photo_file.getvalue()
        user_label = photo_question.strip() or f"Analyze uploaded photo: {photo_file.name}"
        history.append({
            "role": "user",
            "content": user_label,
            "image_bytes": photo_bytes,
            "image_name": photo_file.name,
        })
        with st.chat_message("user", avatar="🧑‍🔧"):
            st.image(photo_bytes, width=320, caption=photo_file.name)
            st.markdown(user_label)
        with st.chat_message("assistant", avatar="⚙️"):
            try:
                with st.spinner("Inspecting photograph with VLM and retrieving manual evidence..."):
                    result = analyze_equipment_photo(photo_file, photo_question, mode, selected_id)
                show_result(result)
                history.append({"role": "assistant", "result": result})
            except RuntimeError as exc:
                st.error(str(exc))
                st.caption("Ensure FastAPI, PostgreSQL, and Ollama (qwen2.5vl) are running.")

with st.expander("🛠️ Maintenance History & Ticket Approval (MCP / LangGraph V3)", expanded=False):
    mcp_user = st.selectbox(
        "Active technician identity (server-side RBAC)",
        ["tech_alice", "sup_bob", "viewer_charlie", "admin_idris"],
        key="mcp_active_user",
        help="viewer_charlie is read-only; ticket drafting and approval are blocked server-side.",
    )
    mcp_eq = st.selectbox(
        "Equipment ID",
        ["PUMP-CR15-01", "PUMP-CRE10-02", "MOTOR-ABB-M3BP-01", "MOTOR-WEG-W22-03"],
        key="mcp_equipment_id",
    )
    col_h, col_t = st.columns(2)
    with col_h:
        if st.button("Load MCP history", use_container_width=True, key="mcp_load_history_btn"):
            try:
                hist_data = api_json("GET", f"/mcp/equipment/{mcp_eq}/history", params={"user_id": mcp_user}, timeout=30)
                st.session_state["mcp_history_view"] = hist_data
            except RuntimeError as exc:
                st.error(str(exc))
    with col_t:
        if st.button("Load open tickets", use_container_width=True, key="mcp_load_tickets_btn"):
            try:
                tkt_data = api_json("GET", f"/mcp/equipment/{mcp_eq}/tickets", params={"user_id": mcp_user}, timeout=30)
                st.session_state["mcp_tickets_view"] = tkt_data
            except RuntimeError as exc:
                st.error(str(exc))

    if st.session_state.get("mcp_history_view"):
        h = st.session_state["mcp_history_view"]
        st.caption(f"History for {h['equipment']['equipment_id']} ({h['equipment']['manufacturer']} {h['equipment']['model']})")
        for ev in h.get("history", []):
            st.markdown(f"- **{ev['event_date']}** ({ev['event_type']}): {ev['summary']}")

    if st.session_state.get("mcp_tickets_view"):
        t = st.session_state["mcp_tickets_view"]
        st.caption(f"Open tickets for {t['equipment']['equipment_id']}: {t['open_ticket_count']}")
        for tk in t.get("open_tickets", []):
            st.markdown(f"- **{tk['ticket_id']}** — {tk['title']} (approved by `{tk['approved_by']}`)")

    st.divider()
    issue_input = st.text_input(
        "Describe maintenance issue to draft a ticket",
        placeholder="e.g., Mechanical seal weeping observed during shift check",
        key="mcp_issue_input",
    )
    if st.button("Propose ticket draft (pauses for approval)", type="primary", key="mcp_draft_btn"):
        try:
            draft = api_json(
                "POST",
                "/mcp/tickets/draft",
                json={"equipment_id": mcp_eq, "issue_summary": issue_input, "user_id": mcp_user},
                timeout=30,
            )
            st.session_state["mcp_pending_draft"] = draft
        except RuntimeError as exc:
            st.error(str(exc))

    pending = st.session_state.get("mcp_pending_draft")
    if pending and pending.get("status") == "awaiting_approval":
        st.warning(f"Pending human approval · Draft `{pending['draft_id']}` (no ticket created yet)")
        st.markdown(f"**Title:** {pending['draft_title']}")
        st.markdown(f"**Description:** {pending['draft_description']}")
        st.caption(f"Content SHA-256: `{pending['content_hash'][:16]}...`")
        c_ok, c_cancel = st.columns(2)
        with c_ok:
            if st.button("Approve exact draft & create ticket", type="primary", use_container_width=True, key="mcp_approve_btn"):
                try:
                    res = api_json(
                        "POST",
                        f"/mcp/tickets/{pending['draft_id']}/approve",
                        json={"content_hash": pending["content_hash"], "user_id": mcp_user},
                        timeout=30,
                    )
                    st.session_state["mcp_pending_draft"] = res
                    tkt = res["ticket_result"]["ticket"]
                    st.success(f"Ticket `{tkt['ticket_id']}` created (idempotent_replay={res['ticket_result']['idempotent_replay']}).")
                except RuntimeError as exc:
                    st.error(str(exc))
        with c_cancel:
            if st.button("Cancel draft", use_container_width=True, key="mcp_cancel_btn"):
                try:
                    res = api_json(
                        "POST",
                        f"/mcp/tickets/{pending['draft_id']}/cancel",
                        json={"user_id": mcp_user},
                        timeout=30,
                    )
                    st.session_state["mcp_pending_draft"] = res
                    st.info(f"Draft `{pending['draft_id']}` cancelled. No ticket created.")
                except RuntimeError as exc:
                    st.error(str(exc))

prompt = st.chat_input("Ask about a fault, procedure, component or diagram...", disabled=not can_ask)
question = prompt or st.session_state.pop("pending_question", None)
if question and question.strip() and can_ask:
    history.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍🔧"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="⚙️"):
        try:
            with st.spinner("Retrieving manufacturer evidence and drafting answer..."):
                result = ask_agent(question.strip(), mode, selected_id)
            show_result(result)
            history.append({"role": "assistant", "result": result})
        except RuntimeError as exc:
            st.error(str(exc))
            st.caption("Please check your FastAPI terminal and try again.")
