"""Look and feel of the dashboard: CSS for Streamlit's DOM plus small HTML helpers (cards, pills, bars, tables).

Colours follow the design mock: dark navy header, mint primary action, white cards on a warm grey page,
teal / blue / amber / slate for the score components, green / amber / red for status.
"""
from __future__ import annotations

import html

import streamlit as st

NAVY = "#17232d"
TEAL = "#0f766e"
MINT = "#5eead4"
BLUE = "#3b6fd8"
AMBER = "#c38a1b"
SLATE = "#64748b"
RED = "#c2410c"
GREEN = "#15803d"
INK = "#1f2933"
MUTED = "#52606d"
LINE = "#e4e6e1"
BACKGROUND = "#f3f4f1"
SURFACE = "#ffffff"
WIDGET_LINE = "#7d8b99"
CODE_TEXT = "#e5e7eb"
COMPONENT_COLORS = {"demand": TEAL, "competition": BLUE, "grid": AMBER, "financial": SLATE, "access": "#8b5cf6"}
COMPONENT_NAMES = {"demand": "Demand", "competition": "Coverage gap", "grid": "Grid feasibility",
                   "financial": "Financials", "access": "Road access"}
DEMAND_RAMP = [[230, 242, 239], [184, 221, 212], [120, 190, 176], [52, 140, 126], [11, 93, 85]]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
html, body, .stApp, [data-testid="stMarkdownContainer"], button, input, select, textarea {{
  font-family: 'IBM Plex Sans', system-ui, sans-serif; }}
.stApp {{ background: {BACKGROUND}; color: {INK}; color-scheme: light; }}
[data-testid="stMainBlockContainer"] {{ color: {INK}; }}
/* Inherit each surface's foreground, including the navy header and code badges. */
.stApp [data-testid="stMarkdownContainer"] {{ color: inherit; }}
header[data-testid="stHeader"] {{ display: none; }}
[data-testid="stMainBlockContainer"], .block-container {{ padding-top: 0 !important; max-width: 1560px; }}
[data-testid="stAppViewContainer"] > section {{ padding-top: 0 !important; }}
h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}
.mono, .gs-mono {{ font-family: 'IBM Plex Mono', ui-monospace, monospace; }}

/* Native widgets must share the cards' light palette even with a saved dark browser theme. */
.stApp [data-testid="stWidgetLabel"], .stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stRadio"] label, .stApp [data-testid="stCheckbox"] label {{ color: {INK}; }}
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p,
.stApp [data-testid="stSliderTickBar"] {{ color: {MUTED}; }}
.stApp [data-testid="stCaptionContainer"] {{ opacity: 1; }}
.stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"],
.stApp [data-baseweb="textarea"], .stApp [data-baseweb="select"] > div,
.stApp [data-testid="stNumberInputContainer"], .stApp [data-testid="stTextInputRootElement"],
.stApp [data-testid="stSelectbox"] [role="group"] {{
  background: {SURFACE}; color: {INK}; border-color: {WIDGET_LINE}; }}
.stApp input:not([type="radio"]):not([type="checkbox"]), .stApp textarea,
.stApp [data-baseweb="select"] [role="combobox"], .stApp [data-baseweb="select"] span {{
  background-color: {SURFACE}; color: {INK}; -webkit-text-fill-color: {INK}; caret-color: {TEAL}; }}
.stApp input::placeholder, .stApp textarea::placeholder {{ color: {MUTED}; opacity: 1; }}
.stApp [data-baseweb="input"]:focus-within, .stApp [data-baseweb="textarea"]:focus-within,
.stApp [data-baseweb="select"] > div:focus-within, .stApp [data-testid="stNumberInputContainer"]:focus-within,
.stApp [data-testid="stTextInputRootElement"]:focus-within,
.stApp [data-testid="stSelectbox"] [role="group"]:focus-within {{ border-color: {TEAL}; box-shadow: 0 0 0 1px {TEAL}; }}
.stApp [data-baseweb="select"] svg {{ color: {MUTED}; }}
.stApp [data-testid="stSelectbox"] button {{ background: {SURFACE}; color: {INK}; }}
.stApp [data-testid="stNumberInput"] button {{ background: #eef2ef; color: {INK}; border-color: {WIDGET_LINE}; }}
.stApp [data-testid="stNumberInput"] button:hover {{ background: #deebe5; color: {TEAL}; }}
.stApp [data-testid="stButton"] button, .stApp [data-testid="stDownloadButton"] button {{
  background: {SURFACE}; color: {INK}; border: 1px solid {WIDGET_LINE}; border-radius: 7px; font-weight: 600; }}
.stApp [data-testid="stButton"] button:hover, .stApp [data-testid="stDownloadButton"] button:hover {{
  background: #e7f4ef; color: #0b5f59; border-color: {TEAL}; }}
.stApp button[data-testid="stBaseButton-primary"],
.stApp button[data-testid="stBaseButton-primaryFormSubmit"] {{
  background: {TEAL}; color: {SURFACE}; border-color: {TEAL}; }}
.stApp button[data-testid="stBaseButton-primary"]:hover,
.stApp button[data-testid="stBaseButton-primaryFormSubmit"]:hover {{
  background: #0b5f59; color: {SURFACE}; border-color: #0b5f59; }}
.stApp [data-testid="stButton"] button:disabled, .stApp [data-testid="stDownloadButton"] button:disabled {{
  background: #eef0ec; color: {MUTED}; border-color: #c5cec7; opacity: 1; }}
.stApp button:focus-visible, .stApp summary:focus-visible {{ outline: 3px solid {TEAL}; outline-offset: 3px; }}
.stApp [data-testid="stExpander"] details {{ background: {SURFACE}; color: {INK}; border-color: {WIDGET_LINE}; }}
.stApp [data-testid="stExpander"] summary {{ color: {INK}; }}
.stApp [data-testid="stExpander"] summary:hover {{ background: #eef5f1; color: #0b5f59; }}
.stApp [data-testid="stExpanderDetails"] {{ background: {SURFACE}; color: {INK}; }}
.stApp [data-testid="stTable"] table {{ background: {SURFACE}; color: {INK}; }}
.stApp [data-testid="stTable"] th {{ background: #e8eeeb; color: {INK}; }}
.stApp [data-testid="stTable"] td, .stApp [data-testid="stTable"] th {{ border-color: {LINE}; }}
.stApp [data-testid="stMarkdownContainer"] :not(pre) > code {{ background: #e7ece9; color: #153d3a; }}
.stApp [data-testid="stCode"] pre, .stApp [data-testid="stCode"] code,
.stApp [data-testid="stCodeBlock"] pre, .stApp [data-testid="stCodeBlock"] code {{
  background: {NAVY}; color: {CODE_TEXT}; }}
.stApp [data-testid="stCode"] code span, .stApp [data-testid="stCodeBlock"] code span {{ color: inherit; }}

/* Dropdowns and chart tooltips render in portals outside the app surface. */
[data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"], [role="listbox"],
[data-testid="stSelectboxVirtualDropdown"] {{
  background: {SURFACE}; color: {INK}; border-color: {WIDGET_LINE}; color-scheme: light; }}
[data-baseweb="popover"] [role="option"], [role="listbox"] [role="option"] {{ background: {SURFACE}; color: {INK}; }}
[data-baseweb="popover"] [role="option"]:hover, [role="listbox"] [aria-selected="true"],
[role="listbox"] [role="option"][data-hovered] [data-item-hl],
[role="listbox"] [role="option"][data-focused] [data-item-hl] {{
  background: #e7f4ef; color: #0b5f59; }}
[data-baseweb="popover"] [role="option"] *, [role="listbox"] [role="option"] * {{ color: inherit; }}
#vg-tooltip-element, .vg-tooltip {{ background: {SURFACE} !important; color: {INK} !important;
  border: 1px solid {WIDGET_LINE} !important; border-radius: 6px; box-shadow: 0 3px 14px #17232d26; }}
#vg-tooltip-element table, #vg-tooltip-element th, #vg-tooltip-element td,
.vg-tooltip table, .vg-tooltip th, .vg-tooltip td {{ background: {SURFACE} !important; color: {INK} !important; }}
#vg-tooltip-element td.key, .vg-tooltip td.key {{ color: {MUTED} !important; }}

/* top bar: full-bleed navy band without changing the layout width */
.st-key-topbar {{ background: {NAVY}; box-shadow: 0 0 0 100vmax {NAVY}; clip-path: inset(-100vmax -100vmax -14px -100vmax);
  color: #f8fafc; padding: 12px 0; margin-bottom: 20px; }}
.st-key-topbar [data-testid="stHorizontalBlock"] {{ align-items: center; }}
.gs-brand {{ color: #fff; font-weight: 700; font-size: 1.15rem; display: flex; gap: 8px; align-items: center; white-space: nowrap; }}
.gs-chips {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
.gs-chip {{ border: 1px solid #3a4a57; color: #e5e7eb; border-radius: 6px; padding: 4px 10px; font-size: .85rem; max-width: 100%; }}
.gs-chip.warn {{ background: #4a3a12; border-color: #7a5d16; color: #fde68a; font-size: .76rem; }}
/* radio groups restyled: nav = tabs on navy, inv_method / ops_ctrl = segmented control */
.st-key-nav [data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]),
.st-key-inv_method [data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]),
.st-key-ops_ctrl [data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) {{ display: none; }}
.st-key-nav [role="radiogroup"] {{ gap: 4px; flex-wrap: wrap; justify-content: center; }}
.st-key-nav [data-testid="stRadioOption"] {{ padding: 6px 14px; border-radius: 6px; cursor: pointer; }}
.st-key-nav [data-testid="stRadioOption"] p {{ color: #cbd5e1; font-weight: 500; white-space: nowrap; }}
.st-key-nav [data-testid="stRadioOption"][data-selected="true"] {{ background: #2b3b49; }}
.st-key-nav [data-testid="stRadioOption"][data-selected="true"] p {{ color: #fff; }}
.st-key-inv_method [role="radiogroup"], .st-key-ops_ctrl [role="radiogroup"] {{ background: #e7e9e4; border-radius: 8px;
  padding: 3px; gap: 2px; flex-wrap: wrap; width: fit-content; max-width: 100%; margin-left: auto; }}
.st-key-inv_method [data-testid="stRadioOption"], .st-key-ops_ctrl [data-testid="stRadioOption"] {{ padding: 5px 12px;
  border-radius: 6px; cursor: pointer; }}
.st-key-inv_method [data-testid="stRadioOption"] p, .st-key-ops_ctrl [data-testid="stRadioOption"] p {{ white-space: normal;
  font-size: .88rem; color: {MUTED}; }}
.st-key-inv_method [data-testid="stRadioOption"][data-selected="true"],
.st-key-ops_ctrl [data-testid="stRadioOption"][data-selected="true"] {{ background: #fff; box-shadow: 0 1px 2px rgba(0,0,0,.08); }}
.st-key-inv_method [data-testid="stRadioOption"][data-selected="true"] p,
.st-key-ops_ctrl [data-testid="stRadioOption"][data-selected="true"] p {{ color: {INK}; font-weight: 600; }}
.st-key-run_agent [data-testid="stButton"] button {{ background: {MINT}; color: {NAVY}; border: 0; font-weight: 600; }}
.st-key-run_agent [data-testid="stButton"] button:hover {{ background: #99f6e4; color: {NAVY}; }}
.st-key-topbar button:focus-visible {{ outline-color: {MINT}; }}

/* cards: any container whose key starts with card */
div[class*="st-key-card"] {{ background: {SURFACE}; color: {INK}; border: 1px solid {LINE}; border-radius: 10px; padding: 14px 16px 20px; }}
div[class*="st-key-card"] [data-testid="stMarkdownContainer"] p:last-child {{ margin-bottom: 0; }}
.gs-table, .gs-table th, .gs-table td {{ border-left: 0 !important; border-right: 0 !important; border-top: 0 !important; }}
.gs-table {{ border: 0 !important; margin: 0; }} .gs-table tr {{ background: transparent !important; }}
.gs-label {{ font-size: .72rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: {MUTED}; margin: 0 0 6px; }}
.gs-sub {{ color: {MUTED}; font-size: .86rem; margin-top: -6px; }}
.gs-big {{ font-family: 'IBM Plex Mono', monospace; font-size: 2.2rem; font-weight: 600; line-height: 1.1; }}
.gs-kpi {{ background: #fff; border: 1px solid {LINE}; border-radius: 10px; padding: 12px 14px; height: 100%; }}
.gs-kpi .gs-label {{ text-transform: none; letter-spacing: 0; font-size: .8rem; font-weight: 500; margin-bottom: 4px; }}
.gs-kpi .v {{ font-family: 'IBM Plex Mono', monospace; font-size: 1.55rem; font-weight: 600; color: {INK}; }}
.gs-kpi .v.good {{ color: {TEAL}; }} .gs-kpi .v.bad {{ color: {RED}; }}
.gs-kpi .s {{ color: {MUTED}; font-size: .8rem; }}
.gs-pill {{ display: inline-block; border-radius: 999px; padding: 2px 9px; font-size: .74rem; font-weight: 600; max-width: 100%; }}
.gs-pill.ok {{ background: #dcf5ec; color: #11634f; }} .gs-pill.warn {{ background: #fdf0d5; color: #8a5a00; }}
.gs-pill.bad {{ background: #fde3dc; color: #a2350d; }} .gs-pill.info {{ background: #e3ecfb; color: #2b55a8; }}
.gs-pill.muted {{ background: #eef0ec; color: {MUTED}; }}
.gs-bar {{ display: grid; grid-template-columns: 1fr auto; gap: 2px 10px; margin: 6px 0 10px; font-size: .86rem; }}
.gs-bar .track {{ grid-column: 1 / 3; height: 6px; background: #eef0ec; border-radius: 3px; overflow: hidden; }}
.gs-bar .fill {{ height: 100%; border-radius: 3px; }}
.gs-bar .val {{ font-family: 'IBM Plex Mono', monospace; }}
.gs-facts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 9rem), 1fr)); gap: 12px 16px; margin-top: 10px; }}
.gs-facts .k {{ color: {MUTED}; font-size: .75rem; }} .gs-facts .v {{ font-weight: 600; font-size: .92rem; }}
.gs-table {{ width: 100%; border-collapse: collapse; font-size: .86rem; }}
.gs-table th {{ text-align: left; font-size: .7rem; letter-spacing: .06em; text-transform: uppercase; color: {MUTED};
  font-weight: 600; padding: 8px 10px; border-bottom: 1px solid {LINE}; }}
.gs-table td {{ padding: 9px 10px; border-bottom: 1px solid #f0f1ee; vertical-align: middle; }}
.gs-table tr.hl td {{ background: #eef7f4; }}
.gs-table td.num {{ font-family: 'IBM Plex Mono', monospace; }}
.gs-stack {{ display: flex; height: 8px; width: 130px; border-radius: 3px; overflow: hidden; background: #eef0ec; }}
.gs-hbar {{ display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(2rem, 1fr) minmax(3rem, auto); align-items: center; gap: 8px; font-size: .84rem; margin: 5px 0; }}
.gs-hbar .t {{ height: 9px; position: relative; }}
.gs-hbar .f {{ position: absolute; top: 0; height: 9px; border-radius: 2px; }}
.gs-hbar .n {{ font-family: 'IBM Plex Mono', monospace; text-align: right; }}
.gs-banner {{ border-radius: 8px; padding: 10px 14px; margin: 4px 0 14px; font-size: .92rem; }}
.gs-banner.ok {{ background: #e3f3ee; border: 1px solid #b9e2d5; }} .gs-banner.warn {{ background: #fdf3e1; border: 1px solid #f1d49a; }}
.gs-banner.bad {{ background: #fde3dc; border: 1px solid #eeb5a6; }}
.gs-alert {{ border-radius: 8px; padding: 9px 12px; margin-bottom: 8px; font-size: .86rem; }}
.gs-alert.critical {{ background: #fde8e2; }} .gs-alert.warning {{ background: #fdf3e1; }} .gs-alert.info {{ background: #e8effc; }}
.gs-alert b.lvl {{ font-size: .68rem; letter-spacing: .06em; margin-right: 6px; }}
.gs-alert.critical b.lvl {{ color: {RED}; }} .gs-alert.warning b.lvl {{ color: #8a5a00; }} .gs-alert.info b.lvl {{ color: {BLUE}; }}
.gs-step {{ background: #fff; border: 1px solid {LINE}; border-top: 4px solid {TEAL}; border-radius: 8px; padding: 10px 12px; height: 100%; }}
.gs-step.review, .gs-step.flagged, .gs-step.fallback, .gs-step.stub {{ border-top-color: #d97706; }}
.gs-step.failed, .gs-step.degraded, .gs-step.unavailable {{ border-top-color: {RED}; }}
.gs-step .h {{ display: flex; justify-content: space-between; font-weight: 600; }}
.gs-step .st {{ font-size: .7rem; font-weight: 700; color: {TEAL}; }}
.gs-step.review .st, .gs-step.flagged .st, .gs-step.fallback .st, .gs-step.stub .st {{ color: #b45309; }}
.gs-step.failed .st, .gs-step.degraded .st, .gs-step.unavailable .st {{ color: {RED}; }}
.gs-step .b {{ font-size: .82rem; margin: 4px 0; }} .gs-step .t {{ font-size: .74rem; color: {MUTED}; font-family: 'IBM Plex Mono', monospace; }}
.gs-why {{ border-bottom: 1px solid #f0f1ee; padding: 8px 0; }} .gs-why:last-child {{ border-bottom: 0; }}
.gs-why .w {{ display: flex; justify-content: space-between; font-size: .78rem; color: {MUTED}; font-family: 'IBM Plex Mono', monospace; }}
.gs-why .ti {{ font-weight: 600; margin: 2px 0; }} .gs-why .d {{ font-size: .84rem; color: #374151; }}
.gs-legend {{ display: flex; gap: 0; margin: 4px 0; }} .gs-legend span {{ flex: 1; height: 10px; }}
.gs-code {{ background: {NAVY}; color: #e5e7eb; border-radius: 6px; padding: 6px 10px; font-family: 'IBM Plex Mono', monospace;
  font-size: .82rem; display: inline-block; }}
[data-testid="stMetric"] {{ background: #fff; border: 1px solid {LINE}; border-radius: 10px; padding: 10px 14px; }}
[data-testid="stMetricValue"] {{ font-family: 'IBM Plex Mono', monospace; }}

/* Let the content reflow; wide data tables scroll inside their own card. */
[data-testid="stColumn"], [data-testid="stVerticalBlock"], [data-testid="stElementContainer"] {{ min-width: 0; }}
[data-testid="stMarkdownContainer"] {{ overflow-wrap: anywhere; }}
.gs-table-scroll {{ width: 100%; max-width: 100%; overflow-x: auto; overscroll-behavior-x: contain; }}
.gs-table-scroll:focus-visible {{ outline: 2px solid {TEAL}; outline-offset: 2px; }}
.gs-table {{ min-width: 100%; }}
.gs-table td.num {{ white-space: nowrap; }}
.gs-stack {{ flex-shrink: 0; }}
.gs-code {{ max-width: 100%; overflow-wrap: anywhere; white-space: normal; }}
.gs-kpi-grid, .gs-stage-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 10rem), 1fr)); gap: 12px; }}
.gs-preview-metrics {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
.gs-kpi, .gs-step {{ min-width: 0; box-sizing: border-box; }}
.gs-kpi .v {{ font-size: clamp(1.15rem, 1.5vw, 1.55rem); overflow-wrap: anywhere; }}
.gs-step .h, .gs-why .w {{ flex-wrap: wrap; gap: 4px 8px; }}
button {{ min-height: 2.5rem; }}
.st-key-nav [data-testid="stRadioOption"]:has(input:checked) {{ background: #2b3b49; }}
.st-key-nav [data-testid="stRadioOption"]:has(input:focus-visible) {{ outline: 2px solid {MINT}; }}

@media (max-width: 1200px) {{
  :is(.st-key-map_layout, .st-key-map_layout > [data-testid="stLayoutWrapper"]) > [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap; }}
  :is(.st-key-map_layout, .st-key-map_layout > [data-testid="stLayoutWrapper"]) > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) {{
    order: -1; flex: 1 1 100%; width: 100%; }}
  :is(.st-key-map_layout, .st-key-map_layout > [data-testid="stLayoutWrapper"]) > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:not(:nth-child(2)) {{
    flex: 1 1 18rem; width: auto; }}
  :is(.st-key-log_top, .st-key-log_top > [data-testid="stLayoutWrapper"]) > [data-testid="stHorizontalBlock"],
  :is(.st-key-log_bottom, .st-key-log_bottom > [data-testid="stLayoutWrapper"]) > [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap; }}
  :is(.st-key-log_top, .st-key-log_top > [data-testid="stLayoutWrapper"]) > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
  :is(.st-key-log_bottom, .st-key-log_bottom > [data-testid="stLayoutWrapper"]) > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{ flex: 1 1 25rem; width: auto; }}
}}
@media (max-width: 1000px) {{
  :is(.st-key-investment_layout, .st-key-investment_layout > [data-testid="stLayoutWrapper"]) > [data-testid="stHorizontalBlock"],
  :is(.st-key-operations_layout, .st-key-operations_layout > [data-testid="stLayoutWrapper"]) > [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap; }}
  :is(.st-key-investment_layout, .st-key-investment_layout > [data-testid="stLayoutWrapper"]) > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
  :is(.st-key-operations_layout, .st-key-operations_layout > [data-testid="stLayoutWrapper"]) > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{ flex: 1 1 100%; width: 100%; }}
}}
@media (max-width: 640px) {{
  [data-testid="stMainBlockContainer"], .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
  div[class*="st-key-card"] {{ padding: 12px; }}
  .st-key-topbar {{ padding-top: 12px; }}
  .st-key-topbar [data-testid="stHorizontalBlock"] {{ gap: .5rem; }}
  [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap; }}
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{ flex: 1 1 100% !important; width: 100% !important; }}
  .st-key-topbar [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child {{ flex: 1 1 45% !important; width: auto !important; }}
  .st-key-topbar [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:nth-child(2) {{ order: 3; }}
  .st-key-topbar [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child {{ flex: 1 1 40% !important; width: auto !important; }}
  .st-key-nav [role="radiogroup"] {{ justify-content: flex-start; }}
  .st-key-nav [data-testid="stRadioOption"] {{ padding: 6px 10px; }}
  .st-key-inv_method [role="radiogroup"], .st-key-ops_ctrl [role="radiogroup"] {{ margin-left: 0; }}
  .gs-kpi-grid, .gs-stage-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }}
  .gs-table th, .gs-table td {{ padding: 8px; }}
}}
</style>
"""

LOGO = ('<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#5eead4" stroke-width="2">'
        '<path d="M12 2l8.66 5v10L12 22l-8.66-5V7z"/><path d="M13 7l-3 6h4l-3 4"/></svg>')


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def md(raw: str) -> None:
    st.markdown(raw, unsafe_allow_html=True)


def label(text: str) -> None:
    md(f'<p class="gs-label">{esc(text)}</p>')


def pill(text: str, kind: str = "ok") -> str:
    return f'<span class="gs-pill {kind}">{esc(text)}</span>'


def kpi(label_: str, value: str, sub: str = "", tone: str = "") -> str:
    return (f'<div class="gs-kpi"><p class="gs-label">{esc(label_)}</p><div class="v {tone}">{esc(value)}</div>'
            f'<div class="s">{esc(sub)}</div></div>')


def kpi_row(items: list[tuple]) -> None:
    md('<div class="gs-kpi-grid">' + "".join(kpi(*it) for it in items) + "</div>")


def bar(label_: str, value: float, color: str, right: str | None = None, vmax: float = 1.0) -> str:
    w = 0 if vmax <= 0 else max(0.0, min(1.0, value / vmax)) * 100
    return (f'<div class="gs-bar"><span>{esc(label_)}</span><span class="val">{esc(right if right is not None else f"{value:.2f}")}'
            f'</span><div class="track"><div class="fill" style="width:{w:.1f}%;background:{color}"></div></div></div>')


def hbars(items: list[tuple[str, float, str]], unit: str = "") -> str:
    """Signed horizontal bars around a zero line (SHAP-style): (label, value, value_text)."""
    if not items:
        return ""
    m = max(abs(v) for _, v, _ in items) or 1.0
    out = []
    for name, v, txt in items:
        w = abs(v) / m * 50
        left = 50 if v >= 0 else 50 - w
        color = TEAL if v >= 0 else RED
        out.append(f'<div class="gs-hbar"><span>{esc(name)}</span><div class="t"><div class="f" '
                   f'style="left:{left:.1f}%;width:{w:.1f}%;background:{color}"></div></div>'
                   f'<span class="n">{esc(txt)}{esc(unit)}</span></div>')
    return "".join(out)


def stack(parts: list[tuple[float, str]]) -> str:
    """Stacked horizontal bar of weighted score components (each part: share of 1.0, colour)."""
    return '<div class="gs-stack">' + "".join(
        f'<span style="width:{max(p, 0) * 100:.1f}%;background:{c}"></span>' for p, c in parts) + "</div>"


def table(headers: list[str], rows: list[list[str]], highlight: set[int] | None = None,
          num_cols: set[int] | None = None) -> str:
    """HTML table; cells are already-escaped HTML."""
    highlight, num_cols = highlight or set(), num_cols or set()
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join(
        f'<tr class="{"hl" if i in highlight else ""}">' +
        "".join(f'<td class="{"num" if j in num_cols else ""}">{c}</td>' for j, c in enumerate(r)) + "</tr>"
        for i, r in enumerate(rows))
    return (f'<div class="gs-table-scroll" tabindex="0" role="region" aria-label="Data table">'
            f'<table class="gs-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def eur(v: float) -> str:
    if v != v:  # NaN
        return "n/a"
    a = abs(v)
    s = f"€{a / 1e6:.2f}M" if a >= 1e6 else (f"€{a / 1e3:.0f}k" if a >= 1e3 else f"€{a:.0f}")
    return ("-" if v < 0 else "") + s
