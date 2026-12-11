"""Obsidian Champagne Gold"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

# Design tokens
INK = "#171411"          # Obsidian application background
CARD = "#211C18"         # Dark charcoal cards
SURFACE = "#302920"      # Deep espresso secondary
BRONZE = "#6B5842"       # Muted gold borders
GOLD = "#C6AA7F"         # Warm champagne primary
PALE = "#E6D3B2"         # Pale champagne key
LIGHT = "#FBF0DC"        # Bright champagne positive
TEXT = "#F1E8D9"         # Warm ivory primary
MUTED = "#D8C7A9"        # Muted beige secondary

# Chart series stay
# Tonal steps between
# Distinguishable one
_TONE_1 = "#D8C39E"
_TONE_2 = "#A08969"
_TONE_3 = "#8A7257"      # Dark champagne negative
_TONE_4 = "#756048"
_TONE_5 = "#4A3D2F"
_TONE_NEUTRAL = "#B9A98F"   # Light bronze neutral

# Aliases kept existing
PRIMARY = GOLD
ACCENT = GOLD
FAINT = BRONZE

# Chart neutrals use
SENTIMENT_COLORS = {"positive": LIGHT, "neutral": _TONE_NEUTRAL, "negative": BRONZE}
EMOTION_COLORS = {
    "anger": _TONE_5,
    "fear": _TONE_3,
    "frustration": _TONE_4,
    "hope": PALE,
    "joy": LIGHT,
    "sadness": _TONE_4,
    "surprise": _TONE_1,
    "neutral": _TONE_NEUTRAL,
}
STANCE_COLORS = {
    "Support": LIGHT,
    "Positive": LIGHT,
    "Oppose": BRONZE,
    "Negative": BRONZE,
    "Concern": _TONE_4,
    "Neutral": _TONE_NEUTRAL,
}
CATEGORICAL = [LIGHT, PALE, _TONE_1, MUTED, _TONE_2, _TONE_3, BRONZE, _TONE_4]

INK_SCALE = [[0, CARD], [0.5, BRONZE], [1, GOLD]]
ACCENT_SCALE = [[0, SURFACE], [0.5, BRONZE], [1, LIGHT]]

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Serif+Text:ital@0;1&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

:root {
  --bg: #171411;
  --card: #211C18;
  --surface: #302920;
  --bronze: #6B5842;
  --gold: #C6AA7F;
  --gold-pale: #E6D3B2;
  --text: #F1E8D9;
  --muted: #D8C7A9;
  --bronze-text: #A8906D;
  --line: rgba(107, 88, 66, 0.42);
  --line-soft: rgba(107, 88, 66, 0.24);
  --serif: 'DM Serif Display', 'Iowan Old Style', Georgia, serif;
  --display: 'DM Serif Display', 'Iowan Old Style', Georgia, serif;
  --body: 'DM Serif Text', 'Iowan Old Style', Georgia, serif;
  --mono: 'IBM Plex Mono', ui-monospace, monospace;
  --r-card: 8px;
  --r-control: 6px;
  --r-small: 4px;
}

/* ---------------------------------------------------------------- foundation */
html { -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility; }
html, body, [class*="css"], .stApp, button, input, textarea, select {
  font-family: var(--body);
  font-variant-numeric: tabular-nums;
  color: var(--text);
}
.stApp, .main, [data-testid="stAppViewContainer"],
.block-container, [data-testid="stMainBlockContainer"] {
  background: var(--bg);
  color: var(--text);
}
.block-container, [data-testid="stMainBlockContainer"] { padding: 1.8rem 2.5rem 3.5rem; }
::selection { background: var(--bronze); color: var(--text); }

h1, h2, h3, h4, h5, h6 {
  color: var(--text);
  font-family: var(--display);
  font-weight: 400;
  letter-spacing: -0.02em;
  text-wrap: balance;
  margin-top: 0;
}
h1 { font-family: var(--serif); font-weight: 400; font-size: clamp(2.3rem, 4vw, 3.1rem); line-height: 1.06; }
h2 { font-size: 1.35rem; line-height: 1.25; margin-top: 2rem; }
h3 { font-size: 1.05rem; line-height: 1.35; }
p, li, label, span { color: var(--text); }
p, li { line-height: 1.65; }
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li { font-size: 0.98rem; color: var(--muted); }
[data-testid="stWidgetLabel"] p { font-size: 0.9rem; font-weight: 500; color: var(--muted); }
[data-testid="stCaptionContainer"], .stCaption,
[data-testid="stCaptionContainer"] p { color: var(--muted); font-size: 0.9rem; }
[data-testid="stHeadingWithActionElements"],
[data-testid="stHeadingWithActionElements"] h1,
[data-testid="stHeadingWithActionElements"] h2,
[data-testid="stHeadingWithActionElements"] h3 { color: var(--text); font-family: var(--display); }
[data-testid="stHeadingWithActionElements"] h1 { font-family: var(--serif); font-weight: 400; }
a, a:visited { color: var(--gold); text-decoration-color: var(--bronze); text-underline-offset: 3px; }
a:hover { color: var(--gold-pale); }
hr { border: 0; border-top: 1px solid var(--line); margin: 1.5rem 0; }
code {
  font-family: var(--mono); font-size: 0.86em;
  color: var(--gold-pale); background: var(--surface);
  border: 1px solid var(--line); border-radius: var(--r-small); padding: 1px 5px;
}
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
::-webkit-scrollbar { width: 9px; height: 9px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--bronze); border: 2px solid var(--bg); }

/* ---------------------------------------------------------------- chrome */
[data-testid="stVerticalBlock"] { gap: 1.1rem; }
[data-testid="stHorizontalBlock"] { gap: 1.2rem; }

[data-testid="stSidebar"] {
  background: var(--card);
  border-right: 1px solid var(--line);
}
[data-testid="stSidebarContent"], [data-testid="stSidebar"] > div:first-child { background: transparent; }
[data-testid="stSidebar"] > div:first-child { padding-top: 1.6rem; }
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea,
[data-testid="stSidebar"] [data-baseweb="select"] div { color: var(--text); }

.st-key-topbar {
  background: rgba(23, 20, 17, 0.94);
  border-bottom: 1px solid var(--line);
  padding: 12px 0 14px;
  margin: 0 0 24px;
  position: sticky;
  top: 0;
  z-index: 100;
  backdrop-filter: blur(8px);
}
.st-key-topbar [data-testid="stHorizontalBlock"] { align-items: center; gap: 0.5rem; }
.st-key-topbar [data-testid="stHorizontalBlock"] > div { margin: 0; padding: 0; }
.cl-footer-rule { border-top: 1px solid var(--line); margin: 2.4rem 0 0.9rem; }
.cl-footer-rule ~ [data-testid="stHorizontalBlock"] { gap: 0.5rem; }
.cl-footer-rule ~ [data-testid="stHorizontalBlock"] > div { margin: 0; padding: 0; }

/* ---------------------------------------------------------------- buttons */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button,
[data-testid="stBaseButton-secondary"] {
  background: var(--surface);
  color: var(--text);
  border: 1px solid var(--bronze);
  border-radius: var(--r-control);
  font-family: var(--mono);
  font-size: 0.86rem;
  font-weight: 500;
  letter-spacing: 0.01em;
  min-height: 2.5rem;
  padding: 0.5rem 1.1rem;
  box-shadow: none;
  transition: background 140ms ease, color 140ms ease, border-color 140ms ease;
}
.stButton > button p, .stDownloadButton > button p, .stFormSubmitButton > button p,
.stButton > button span, .stDownloadButton > button span, .stFormSubmitButton > button span {
  color: inherit; margin: 0;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
  background: var(--bronze);
  border-color: var(--gold);
  color: var(--text);
}
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible,
.stFormSubmitButton > button:focus-visible { outline: 2px solid var(--gold); outline-offset: 2px; }
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"],
button[kind="primary"], button[data-testid="stBaseButton-primary"] {
  background: var(--gold);
  color: var(--bg);
  border-color: var(--gold);
  box-shadow: none;
}
.stButton > button[kind="primary"] p, .stDownloadButton > button[kind="primary"] p,
.stFormSubmitButton > button[kind="primary"] p, button[kind="primary"] p,
button[data-testid="stBaseButton-primary"] p, button[kind="primary"] span { color: var(--bg); }
.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover,
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
  background: var(--gold-pale);
  border-color: var(--gold-pale);
  color: var(--bg);
}
.stButton > button[kind="primary"]:active, button[kind="primary"]:active { background: var(--bronze); color: var(--text); }
.stButton > button:disabled, .stDownloadButton > button:disabled,
.stFormSubmitButton > button:disabled { opacity: 0.45; background: var(--card); color: var(--muted); }

.st-key-topbar button, .cl-footer-rule ~ [data-testid="stHorizontalBlock"] button {
  width: 100%; height: 2.5rem; min-height: 2.5rem; padding: 0 0.6rem; white-space: nowrap;
}
.st-key-topbar button[kind="primary"],
.cl-footer-rule ~ [data-testid="stHorizontalBlock"] button[kind="primary"] {
  background: var(--gold); color: var(--bg); border-color: var(--gold);
}
.st-key-theme_toggle button {
  width: 2.5rem !important; height: 2.5rem; min-height: 2.5rem;
  padding: 0 !important; margin: 0 auto; font-size: 1.05rem;
}

/* ---------------------------------------------------------------- inputs */
[data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"],
[data-testid="stTextAreaRootElement"], [data-testid="stDateInput"] [role="group"],
[data-testid="stSelectbox"] [role="group"], [data-testid="stMultiSelect"] [role="group"],
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div {
  background: var(--surface);
  border: 1px solid var(--bronze);
  border-radius: var(--r-control);
  box-shadow: none;
}
input, textarea { font-family: var(--body); font-size: 0.94rem; color: var(--text) !important; }
input::placeholder, textarea::placeholder { color: var(--bronze-text); }
:is([data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"],
   [data-testid="stTextAreaRootElement"], [data-testid="stSelectbox"] [role="group"],
   [data-testid="stMultiSelect"] [role="group"], [data-baseweb="input"],
   [data-baseweb="select"] > div):focus-within,
[data-baseweb="input"]:focus-within, [data-baseweb="textarea"]:focus-within {
  border-color: var(--gold);
  box-shadow: 0 0 0 1px var(--gold);
}
[data-testid="stNumberInputContainer"] button { background: transparent; }
[data-testid="stMultiSelect"] [data-tag] {
  background: var(--card); border: 1px solid var(--bronze);
  border-radius: var(--r-small); color: var(--text);
}
[data-testid="stMultiSelect"] [data-tag] span,
[data-testid="stMultiSelect"] [data-tag] button { color: var(--text); }
[data-testid="stCheckbox"] label > div:first-child { border-radius: var(--r-small); }

/* Widget icons live in portals outside the themed app root and revert to a
   black default, so pin them to the champagne accent explicitly. */
[data-testid="stMultiSelect"] svg,
[data-testid="stNumberInputContainer"] svg,
[data-testid="stDateInput"] svg,
[role="listbox"] svg {
  color: var(--gold);
  fill: currentColor;
  stroke: currentColor;
}
/* Streamlit 1.65 renders the chevron as a button labelled "Open" (not the old
   BaseWeb element). Replace just that icon with one plain down arrow. The
   topbar/footer rule above would otherwise stretch this button to 100% width
   and push the arrow out of centre, so pin its box back here. */
[data-testid="stSelectbox"] button[aria-label="Open"],
[data-testid="stSelectbox"] button[aria-label="Clear value"] {
  width: auto !important;
  height: 100% !important;
  min-height: 0 !important;
  flex: 0 0 auto;
  padding: 0 0.4rem !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  background: transparent !important;
  border: 0 !important;
  box-shadow: none !important;
}
[data-testid="stSelectbox"] button[aria-label="Open"] svg { display: none; }
[data-testid="stSelectbox"] button[aria-label="Open"]::after {
  content: "↓";
  display: block;
  margin: auto;
  color: var(--gold);
  font-family: var(--mono);
  font-size: 1rem;
  font-weight: 600;
  line-height: 1;
}
[data-testid="stSelectbox"] button[aria-label="Clear value"] svg {
  color: var(--gold);
  fill: currentColor;
}
/* Keep the floating dropdown and its options legible on the dark surface. */
[data-testid="stSelectboxVirtualDropdown"] {
  background: var(--surface) !important;
  border: 1px solid var(--bronze) !important;
}
[data-testid="stSelectboxVirtualDropdown"] [role="option"] { padding: 10px 14px; font-size: 0.92rem; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"] * { color: var(--text) !important; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover *,
[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] * { color: var(--gold) !important; }
[data-testid="stSelectbox"] input {
  color: var(--text) !important;
  font-size: 0.92rem !important;
}
[data-testid="stSelectbox"] input::placeholder { color: var(--bronze-text) !important; }

[role="listbox"], [data-baseweb="popover"], [data-baseweb="menu"],
[data-testid="stPopover"] > div {
  background: var(--surface);
  border: 1px solid var(--bronze);
  border-radius: var(--r-control);
  box-shadow: 0 10px 28px rgba(0, 0, 0, 0.55);
  color: var(--text);
}
[role="listbox"] [role="option"], [data-baseweb="menu"] li {
  background: var(--surface); color: var(--text); border-bottom: 1px solid transparent;
}
[role="listbox"] [role="option"]:hover, [data-baseweb="menu"] li:hover,
[role="listbox"] [role="option"][aria-selected="true"] {
  background: var(--card); color: var(--gold); border-bottom-color: var(--line);
}

[data-testid="stTabs"] [data-baseweb="tab-list"] {
  gap: 28px; padding: 0; border-bottom: 1px solid var(--line); border-radius: 0;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
  padding: 10px 0; border-radius: 0; background: transparent;
  color: var(--muted); font-family: var(--mono);
  font-size: 0.85rem; font-weight: 500; letter-spacing: 0.08em; text-transform: uppercase;
}
[data-testid="stTabs"] [data-baseweb="tab"]:hover { color: var(--gold); }
[data-testid="stTabs"] [aria-selected="true"] { background: transparent; color: var(--gold); }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background: var(--gold); height: 2px; }
[data-testid="stTabs"] [data-baseweb="tab-border"] { display: none; }
[data-testid="stTabs"] [data-baseweb="tab-panel"] { padding-top: 1.4rem; }

[data-testid="stFileUploaderDropzone"] {
  background: var(--card); border: 1px dashed var(--bronze); border-radius: var(--r-card);
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--gold); background: var(--surface); }
[data-testid="stFileUploaderDropzone"] button {
  border: 1px solid var(--bronze); border-radius: var(--r-control);
  background: var(--surface); color: var(--text);
}
[data-testid="stProgress"] [role="progressbar"] { background: var(--surface); border-radius: 999px; }
[data-testid="stProgress"] [role="progressbar"] > div { background: var(--gold); border-radius: 999px; }

/* ---------------------------------------------------------------- data surfaces */
div[data-testid="stMetric"] {
  background: var(--card); border: 1px solid var(--line);
  border-radius: var(--r-card); padding: 1rem 1.15rem;
}
div[data-testid="stMetricLabel"] p {
  font-family: var(--body); color: var(--muted);
  text-transform: uppercase; letter-spacing: 0.12em; font-size: 0.78rem; font-weight: 500;
}
div[data-testid="stMetricValue"] {
  font-family: var(--display); font-weight: 400; color: var(--gold-pale);
  font-variant-numeric: tabular-nums;
}
div[data-testid="stDataFrame"] {
  border: 1px solid var(--line); border-radius: var(--r-card); overflow: hidden;
  background: var(--card);
}
[data-testid="stDataFrame"] iframe, [data-testid="stDataEditor"] iframe { border: 0; background: var(--card); }
[data-testid="stDataFrame"] [role="columnheader"], [data-testid="stDataEditor"] [role="columnheader"] {
  background: var(--surface); color: var(--gold);
  font-family: var(--display); font-size: 0.86rem; font-weight: 400;
  letter-spacing: 0.06em; text-transform: uppercase;
}
[data-testid="stDataFrame"] [role="gridcell"], [data-testid="stDataEditor"] [role="gridcell"] {
  background: var(--card); color: var(--text); border-color: var(--line-soft);
  font-size: 0.86rem; font-variant-numeric: tabular-nums;
}
[data-testid="stDataFrame"] [role="gridcell"]:hover, [data-testid="stDataEditor"] [role="gridcell"]:hover {
  background: var(--surface);
}
[data-testid="stExpander"] {
  background: var(--card); border: 1px solid var(--line);
  border-radius: var(--r-card); margin: 12px 0;
}
[data-testid="stExpander"] details, [data-testid="stExpander"] > div { background: var(--card); }
[data-testid="stExpander"] summary {
  padding: 14px 16px; color: var(--gold);
  font-family: var(--display); font-size: 0.84rem; font-weight: 400;
  letter-spacing: 0.08em; text-transform: uppercase;
}
[data-testid="stExpander"] summary:hover { color: var(--gold-pale); }
[data-testid="stExpanderDetails"] { padding: 0 16px 16px; color: var(--text); }
div[data-testid="stForm"] {
  background: var(--card); border: 1px solid var(--line);
  border-radius: var(--r-card); padding: 1.6rem;
}

/* ---------------------------------------------------------------- components */
.cl-hero {
  border-bottom: 1px solid var(--line);
  padding: 0 0 1.8rem;
  margin-bottom: 2rem;
}
.cl-eyebrow {
  font-family: var(--mono); font-size: 0.86rem; font-weight: 600;
  letter-spacing: 0.22em; text-transform: uppercase; color: var(--gold);
  margin-bottom: 0.8rem;
}
.cl-hero h1 { margin: 0 0 0.6rem; }
.cl-hero p.cl-sub { color: var(--muted); max-width: 700px; margin: 0; font-size: 1rem; }
.cl-page-head {
  border-bottom: 1px solid var(--line);
  padding-bottom: 1rem;
  margin-bottom: 1.6rem;
}
.cl-page-head h1 { margin: 0 0 0.5rem; }
.cl-page-head p { color: var(--muted); max-width: 820px; margin: 0; }

.cl-section {
  display: flex; align-items: baseline; justify-content: space-between; gap: 16px;
  border-top: 1px solid var(--line); border-bottom: 1px solid var(--line-soft);
  padding: 0.9rem 0 1rem; margin: 2rem 0 1.1rem;
}
.cl-section h3 { margin: 0; font-family: var(--display); font-size: 1.1rem; font-weight: 400; }
.cl-section > span { max-width: 45%; color: var(--muted); font-family: var(--mono); font-size: 0.86rem; line-height: 1.4; text-align: right; }

.cl-panel, [class*="st-key-panel_"] {
  background: var(--card);
  border: 1px solid var(--line) !important;
  border-radius: var(--r-card);
  padding: 20px 22px;
  height: 100%;
  box-shadow: 0 2px 12px rgba(0, 0, 0, 0.28);
}
.cl-panel-title {
  font-family: var(--display); font-size: 0.86rem; font-weight: 400;
  letter-spacing: 0.12em; text-transform: uppercase; color: var(--gold);
  margin-bottom: 1rem;
}
.cl-metric { border: 0; padding: 0; height: 100%; }
.cl-metric-label {
  display: flex; align-items: center; gap: 8px;
  font-family: var(--mono); font-size: 0.8rem; font-weight: 500;
  letter-spacing: 0.1em; text-transform: uppercase; color: var(--muted);
}
.cl-metric-icon { color: var(--gold); font-size: 0.9rem; line-height: 1; }
.cl-metric-value {
  font-family: var(--display); font-size: 2.4rem; font-weight: 400;
  color: var(--gold-pale); line-height: 1.1; margin-top: 0.7rem;
  font-variant-numeric: tabular-nums;
}
.cl-metric-sub { color: var(--muted); font-size: 0.86rem; margin-top: 4px; }
.cl-metric-value.good { color: var(--gold-pale); }
.cl-metric-value.bad { color: var(--gold); }

.cl-note {
  border: 0; border-left: 2px solid var(--gold);
  border-radius: 0 var(--r-small) var(--r-small) 0;
  padding: 12px 16px; background: var(--surface); color: var(--text);
  font-size: 0.92rem; line-height: 1.55;
}
.cl-note.warn, .cl-note.danger { border-left-color: var(--bronze); }
.cl-note.ok { border-left-color: var(--gold-pale); }
.cl-note strong { color: var(--gold-pale); font-weight: 600; }

.cl-comment {
  border: 0; border-left: 2px solid var(--bronze); border-radius: 0;
  padding: 4px 0 4px 16px; margin-bottom: 18px;
  font-size: 0.94rem; line-height: 1.7; color: var(--text);
}
.cl-comment-meta {
  display: flex; flex-wrap: wrap; gap: 8px; margin-top: 6px;
  font-family: var(--mono); font-size: 0.78rem; color: var(--muted);
}
.cl-empty {
  text-align: left; padding: 44px 0;
  border-top: 1px solid var(--bronze); border-bottom: 1px solid var(--line);
}
.cl-empty h3 { margin: 0 0 10px; font-family: var(--serif); font-weight: 400; font-size: 1.7rem; }
.cl-empty p { color: var(--muted); max-width: 620px; margin: 0 0 22px; }

.cl-tag {
  font-family: var(--mono); font-size: 0.78rem; font-weight: 600;
  letter-spacing: 0.1em; text-transform: uppercase; color: var(--bronze-text);
}
.cl-tag.is-on { color: var(--gold); }
.cl-nav-label {
  font-family: var(--mono); font-size: 0.78rem; font-weight: 600;
  letter-spacing: 0.16em; text-transform: uppercase; color: var(--bronze-text);
  margin: 24px 0 10px;
}
.cl-brand {
  display: flex; align-items: center; gap: 10px;
  padding: 0 0 16px; margin-bottom: 18px; border-bottom: 1px solid var(--line);
}
.cl-logo {
  width: 30px; height: 30px; border-radius: var(--r-control);
  background: var(--gold); color: var(--bg);
  display: flex; align-items: center; justify-content: center;
  font-family: var(--mono); font-size: 0.78rem; font-weight: 700; letter-spacing: 0.04em;
}
.cl-brand-name { font-family: var(--serif); font-size: 1.25rem; color: var(--text); line-height: 1; }
.cl-brand-tag {
  font-family: var(--mono); font-size: 0.82rem; font-weight: 500;
  letter-spacing: 0.14em; text-transform: uppercase; color: var(--bronze-text); margin-top: 3px;
}
.cl-status { border-top: 1px solid var(--line); padding-top: 12px; margin-top: 8px; }
.cl-status-row { font-family: var(--mono); display: flex; justify-content: space-between; gap: 10px; padding: 5px 0; font-size: 0.86rem; }
.cl-status-row > span:first-child { color: var(--muted); }
.cl-status-row > span:last-child {
  color: var(--text); text-align: right; max-width: 150px;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-variant-numeric: tabular-nums;
}
.cl-status-row .is-muted { color: var(--bronze-text); }
.cl-status-row .is-live { color: var(--gold); }

.cl-button-group-row, .cl-button-group-col {
  display: flex; gap: 10px; margin-bottom: 14px; padding-bottom: 10px;
  border-bottom: 1px solid var(--line);
}
.cl-button-group-col { flex-direction: column; align-items: flex-start; }
.cl-button-group-row button, .cl-button-group-col button {
  border: 0; border-bottom: 2px solid transparent; border-radius: 0;
  background: transparent; color: var(--muted); box-shadow: none;
  font-family: var(--display); font-size: 0.82rem; font-weight: 500;
  letter-spacing: 0.08em; text-transform: uppercase; padding: 8px 0; min-height: auto;
}
.cl-button-group-row button p, .cl-button-group-col button p { color: inherit; text-align: center; }
.cl-button-group-row button:hover, .cl-button-group-col button:hover { color: var(--text); border-bottom-color: var(--gold); }
.cl-button-group-row button[kind="primary"], .cl-button-group-col button[kind="primary"] {
  background: transparent; color: var(--gold); border-bottom-color: var(--gold);
}

/* Key Insight shares the analytics panel container; the gold rule marks it. */
[class*="st-key-panel_key_insight"] { border-left: 3px solid var(--gold) !important; }
.cl-insight-text {
  color: var(--text); font-size: 1rem; line-height: 1.7;
  margin: 0 0 1.2rem; max-width: 860px;
}

.cl-steps { border-top: 1px solid var(--bronze); }
.cl-step { display: grid; grid-template-columns: 34px 1fr; gap: 12px; padding: 14px 0; border-bottom: 1px solid var(--line); }
.cl-step-num { font-family: var(--mono); font-size: 0.8rem; letter-spacing: 0.14em; color: var(--gold); padding-top: 3px; }
.cl-step-title { font-family: var(--display); font-size: 0.96rem; font-weight: 400; color: var(--text); }
.cl-step-text { color: var(--muted); font-size: 0.86rem; line-height: 1.55; margin: 5px 0 0; }

.st-key-topbar [data-testid="stSelectbox"],
.cl-evidence-dropdown [data-testid="stSelectbox"] { margin: 0; padding: 0; border: 0; width: 100%; }
.st-key-topbar [data-testid="stSelectbox"] [data-baseweb="select"] > div,
.cl-evidence-dropdown [data-testid="stSelectbox"] [data-baseweb="select"] > div {
  height: 2.5rem; min-height: 2.5rem; padding: 0 0.6rem;
  border: 1px solid var(--bronze); border-radius: var(--r-control);
  background: var(--surface); color: var(--text);
  font-family: var(--mono); font-size: 0.86rem; font-weight: 500;
  display: flex; align-items: center;
}

/* ---------------------------------------------------------------- feedback */
[data-testid="stAlert"] {
  background: var(--surface); border: 1px solid var(--line);
  border-left: 2px solid var(--gold); border-radius: var(--r-card); color: var(--text);
}
[data-testid="stAlert"] p { color: var(--text); }
[data-testid="stToast"] {
  background: var(--surface); border: 1px solid var(--bronze);
  border-radius: var(--r-card); box-shadow: 0 10px 28px rgba(0, 0, 0, 0.5);
}

@media (max-width: 1100px) {
  .block-container, [data-testid="stMainBlockContainer"] { padding-left: 1.5rem; padding-right: 1.5rem; }
}
@media (max-width: 760px) {
  .block-container, [data-testid="stMainBlockContainer"] { padding: 1.2rem 1rem 3rem; }
  h1 { font-size: 2rem; }
  .cl-panel { padding: 16px; }
  .cl-section > span { display: none; }
}
/* THEME_FILTER */
</style>
"""


def inject_css() -> None:
    light = st.session_state.get("theme", "light") == "light"
    invert = "html { filter: invert(1) hue-rotate(180deg); }" if light else ""
    st.markdown(_CSS.replace("/* THEME_FILTER */", invert), unsafe_allow_html=True)


def apply_plotly_theme(
    fig: go.Figure, *, height: int | None = None, showlegend: bool | None = None
) -> go.Figure:
    fig.update_layout(
        font=dict(family="'DM Serif Text', 'Iowan Old Style', Georgia, serif", color=TEXT, size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=6, r=6, t=34, b=6),
        colorway=CATEGORICAL,
        hoverlabel=dict(
            bgcolor=SURFACE,
            bordercolor=BRONZE,
            font=dict(color=TEXT, size=12, family="'DM Serif Text', 'Iowan Old Style', Georgia, serif"),
        ),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
            font=dict(family="'IBM Plex Mono', monospace", size=11, color=MUTED),
            bgcolor="rgba(48,41,32,0.85)", bordercolor=BRONZE, borderwidth=1,
        ),
    )
    if height is not None:
        fig.update_layout(height=height)
    if showlegend is not None:
        fig.update_layout(showlegend=showlegend)
    axis_font = dict(family="'IBM Plex Mono', monospace", color=MUTED, size=11)
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=BRONZE, tickfont=axis_font, title_font=axis_font)
    fig.update_yaxes(
        showgrid=True, gridcolor="rgba(107,88,66,0.30)", zeroline=False,
        linecolor=BRONZE, tickfont=axis_font, title_font=axis_font,
    )
    return fig
