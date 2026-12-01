"""Centralised styling: one stylesheet plus a few small HTML helpers.

Visual direction: dark technical frame, after dashboardblocks.com.
- Near-black page, dashed hairline guides that run edge to edge.
- A "+" sits wherever two guides cross and on every framed box's corners.
- Stat rows are a strip of cells split by dashed lines, not boxed cards.
- Large, light-weight numbers; one blue accent; zero border radius.

    background  #0A0A0A
    surface     #141414   inputs, tab track, secondary buttons
    line        #262626   solid borders
    guide       #3A3A3A   dashed frame lines
    plus        #8A8A8A   "+" marks
    muted-fg    #A1A1A1
    fg          #FAFAFA
    accent      #3B82F6

The sidebar and the app menu (three dots) are hidden on purpose.
"""

from __future__ import annotations

import html

import streamlit as st


# ---------- Reusable CSS fragments ----------
# Eight bars drawn as one CSS background: a "+" at each corner of a box
# that is inset by -6px. Reused by every framed element.
_CORNER_PLUSES = """
        linear-gradient(var(--plus), var(--plus)) left 0 top 5px / 11px 1px no-repeat,
        linear-gradient(var(--plus), var(--plus)) left 5px top 0 / 1px 11px no-repeat,
        linear-gradient(var(--plus), var(--plus)) right 0 top 5px / 11px 1px no-repeat,
        linear-gradient(var(--plus), var(--plus)) right 5px top 0 / 1px 11px no-repeat,
        linear-gradient(var(--plus), var(--plus)) left 0 bottom 5px / 11px 1px no-repeat,
        linear-gradient(var(--plus), var(--plus)) left 5px bottom 0 / 1px 11px no-repeat,
        linear-gradient(var(--plus), var(--plus)) right 0 bottom 5px / 11px 1px no-repeat,
        linear-gradient(var(--plus), var(--plus)) right 5px bottom 0 / 1px 11px no-repeat"""

# Same idea for a vertical edge: a "+" at its top and bottom only.
_EDGE_PLUSES = """
        linear-gradient(var(--plus), var(--plus)) left 0 top 5px / 11px 1px no-repeat,
        linear-gradient(var(--plus), var(--plus)) left 5px top 0 / 1px 11px no-repeat,
        linear-gradient(var(--plus), var(--plus)) left 0 bottom 5px / 11px 1px no-repeat,
        linear-gradient(var(--plus), var(--plus)) left 5px bottom 0 / 1px 11px no-repeat"""

# A horizontal dashed line (4px dash, 4px gap) used for the frame guides.
_DASH_H = "repeating-linear-gradient(90deg, var(--guide) 0 4px, transparent 4px 8px)"


# ---------- Global stylesheet ----------
# Placeholders (CORNER_PLUSES, EDGE_PLUSES, DASH_H) are swapped for the fragments above.
CUSTOM_CSS = (
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Geist:wght@300;400;500;600;700&family=Geist+Mono:wght@400;500&display=swap');

:root {
    --bg: #0A0A0A;
    --surface: #141414;
    --surface-2: #1C1C1C;
    --line: #262626;
    --guide: #3A3A3A;
    --plus: #8A8A8A;
    --muted-fg: #A1A1A1;
    --fg: #FAFAFA;
    --accent: #3B82F6;
    --gutter: 2.75rem;
    --sans: "Geist", ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
    --mono: "Geist Mono", ui-monospace, "SF Mono", monospace;
}

/* ---------- Zero radius everywhere (round dots and radio marks excepted) ---------- */
.stApp *:not(.dot):not([data-testid="stRadioOption"] *):not([role="slider"]) { border-radius: 0 !important; }

/* ---------- Type ---------- */
html, body, .stApp { font-family: var(--sans); color: var(--fg); background: var(--bg); }
.stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea,
.stApp button, .stApp [data-baseweb="select"], .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"],
.section-title, .page-header, .empty-state, .badge {
    font-family: var(--sans);
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { letter-spacing: -0.03em; color: var(--fg); font-weight: 600; }
.stApp code { font-family: var(--mono); font-size: 0.85em; background: var(--surface-2); color: var(--fg); }
[data-testid="stCaptionContainer"], .stApp small { color: var(--muted-fg); }
.stApp [data-testid="stWidgetLabel"] p { color: var(--muted-fg); font-size: 0.85rem; }

/* ---------- Chrome: no sidebar, no app menu ---------- */
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"],
[data-testid="stMainMenu"] { display: none !important; }
[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stAppViewContainer"], [data-testid="stMain"] { overflow-x: hidden; background: var(--bg); }

/* ---------- The frame: dashed vertical guides around the content column ---------- */
[data-testid="stMainBlockContainer"], .block-container {
    max-width: 1240px;
    height: auto !important;
    min-height: 100vh;
    flex: 0 0 auto !important;
    padding: 3.5rem var(--gutter) 5rem var(--gutter) !important;
    border-left: 1px dashed var(--guide);
    border-right: 1px dashed var(--guide);
}

/* full-bleed dashed horizontal guide + a "+" on each vertical guide */
.page-header, .section-title { position: relative; }
.page-header::before, .section-title::before {
    content: "";
    position: absolute;
    left: 50%;
    width: 100vw;
    height: 1px;
    transform: translateX(-50%);
    background: DASH_H;
    pointer-events: none;
}
.page-header::after, .section-title::after {
    content: "";
    position: absolute;
    left: calc(-1 * var(--gutter) - 6px);
    right: calc(-1 * var(--gutter) - 6px);
    height: 11px;
    pointer-events: none;
    background:
        linear-gradient(var(--plus), var(--plus)) left 0 top 5px / 11px 1px no-repeat,
        linear-gradient(var(--plus), var(--plus)) left 5px top 0 / 1px 11px no-repeat,
        linear-gradient(var(--plus), var(--plus)) right 0 top 5px / 11px 1px no-repeat,
        linear-gradient(var(--plus), var(--plus)) right 5px top 0 / 1px 11px no-repeat;
}

/* ---------- Page header ---------- */
.page-header {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 20px;
    flex-wrap: wrap;
    padding-bottom: 36px;
    margin: 0 0 28px 0;
}
.page-header::before { bottom: 0; }
.page-header::after { bottom: -5px; }
.page-header h1 {
    margin: 0;
    padding: 0;
    font-size: clamp(2.2rem, 4.4vw, 3.4rem);
    font-weight: 600;
    line-height: 1.02;
    letter-spacing: -0.045em;
    color: var(--fg);
}
.page-header p { margin: 14px 0 0 0; font-size: 1.05rem; line-height: 1.5; color: var(--muted-fg); max-width: 58ch; }

/* ---------- Section titles ---------- */
.section-title {
    margin: 56px 0 22px 0;
    padding-top: 40px;
    font-size: 1.6rem;
    font-weight: 600;
    letter-spacing: -0.035em;
    color: var(--fg);
}
.section-title::before { top: 0; }
.section-title::after { top: -5px; }

/* ---------- Badge ---------- */
.badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 12px;
    border: 1px solid var(--line);
    background: var(--surface);
    font-size: 0.8rem;
    font-weight: 500;
    color: var(--fg);
    white-space: nowrap;
}
.badge .dot { width: 7px; height: 7px; border-radius: 999px; background: var(--muted-fg); }
.badge-ok .dot { background: var(--accent); }
.badge-warn .dot { background: #F59E0B; }
.badge .num { font-family: var(--mono); color: var(--muted-fg); font-weight: 400; }

/* ---------- Tabs: square segmented control ---------- */
.stTabs [role="tablist"] {
    display: inline-flex;
    width: fit-content;
    max-width: 100%;
    overflow-x: auto;
    gap: 0;
    padding: 3px;
    background: var(--surface);
    border: 1px solid var(--line) !important;
    box-shadow: none !important;
}
.stTabs [role="tablist"]::after, .stTabs [role="tablist"]::before { display: none !important; }
.stTabs [role="tab"] {
    height: 32px;
    padding: 0 16px !important;
    margin: 0 !important;
    display: inline-flex;
    align-items: center;
    border: 0 !important;
    color: var(--muted-fg);
    background: transparent;
    cursor: pointer;
}
.stTabs [role="tab"] p { font-size: 0.875rem; font-weight: 500; color: inherit; }
.stTabs [role="tab"]:hover { color: var(--fg); }
.stTabs [role="tab"][aria-selected="true"] { background: var(--fg) !important; color: var(--bg) !important; }
.stTabs [role="tab"]:focus-visible { outline: 1px solid var(--accent); outline-offset: 2px; }
.stTabs .react-aria-SelectionIndicator,
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] { display: none !important; }
.stTabs [role="tabpanel"] { padding-top: 6px; }

/* ---------- Buttons ---------- */
.stApp .stButton > button,
.stApp .stDownloadButton > button {
    min-height: 42px;
    padding: 0 20px;
    font-size: 0.95rem;
    font-weight: 500;
    box-shadow: none;
    transition: background-color 0.12s ease, border-color 0.12s ease;
}
.stApp .stButton > button[kind="primary"] { background: #E5E5E5; border: 1px solid #E5E5E5; color: var(--bg); }
.stApp .stButton > button[kind="primary"]:hover { background: #FFFFFF; border-color: #FFFFFF; color: var(--bg); }
.stApp .stButton > button[kind="primary"] p { color: var(--bg); }
.stApp .stButton > button[kind="secondary"],
.stApp .stDownloadButton > button { background: var(--surface); border: 1px solid var(--line); color: var(--fg); }
.stApp .stButton > button[kind="secondary"]:hover,
.stApp .stDownloadButton > button:hover { background: var(--surface-2); border-color: #404040; color: var(--fg); }
.stApp button:focus-visible { outline: 1px solid var(--accent); outline-offset: 2px; }

/* ---------- Stat strip: a row of metrics becomes framed cells ---------- */
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {
    position: relative;
    gap: 0 !important;
    margin: 8px calc(-1 * var(--gutter)) !important;
    width: calc(100% + 2 * var(--gutter)) !important;
    max-width: none !important;
}
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"])::before,
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"])::after {
    content: "";
    position: absolute;
    left: 50%;
    width: 100vw;
    height: 1px;
    transform: translateX(-50%);
    background: DASH_H;
    pointer-events: none;
}
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"])::before { top: 0; }
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"])::after { bottom: 0; }
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] {
    position: relative;
    border-right: 1px dashed var(--guide);
}
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"]:last-child { border-right: 0; }
/* "+" at the top and bottom of every cell's left edge, and the row's right edge */
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"]::before,
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"]:last-child::after {
    content: "";
    position: absolute;
    top: -5px;
    bottom: -5px;
    width: 11px;
    z-index: 2;
    pointer-events: none;
    background: EDGE_PLUSES;
}
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"]::before { left: -6px; }
[data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"]:last-child::after { right: -6px; }

[data-testid="stMetric"] {
    background: transparent;
    border: 0;
    padding: 34px 32px 34px 32px;
}
[data-testid="stMetricLabel"] p { font-size: 1rem; font-weight: 400; color: var(--muted-fg); }
[data-testid="stMetricValue"] {
    margin-top: 6px;
    font-weight: 300;
    font-size: 3rem;
    line-height: 1.05;
    letter-spacing: -0.03em;
    color: var(--fg);
    font-variant-numeric: tabular-nums;
}
[data-testid="stMetricDelta"] { font-size: 0.85rem; }

/* ---------- Framed boxes: charts and empty state get corner "+" marks ---------- */
[data-testid="stPlotlyChart"],
.empty-state {
    position: relative;
    background: transparent;
    border: 1px dashed var(--guide);
    overflow: visible !important;
}
[data-testid="stPlotlyChart"] { padding: 12px 8px; }
[data-testid="stPlotlyChart"]::before,
.empty-state::before {
    content: "";
    position: absolute;
    inset: -6px;
    z-index: 2;
    pointer-events: none;
    background: CORNER_PLUSES;
}

/* ---------- Inputs & containers ---------- */
.stApp [data-baseweb="select"] > div,
.stApp [data-baseweb="input"],
.stApp [data-baseweb="textarea"],
.stApp [data-baseweb="base-input"] {
    background: var(--surface);
    border-color: var(--line);
}
[data-testid="stExpander"] details { border: 1px solid var(--line); background: transparent; }
[data-testid="stExpander"] summary p { font-size: 0.9rem; font-weight: 500; }
[data-testid="stFileUploaderDropzone"] { border: 1px dashed var(--guide); background: transparent; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); }

/* ---------- Import row: upload box, dropdown and button share one height ---------- */
.st-key-import_row { --row-h: 64px; }
.st-key-import_row [data-testid="stFileUploaderDropzone"] {
    box-sizing: border-box; height: var(--row-h) !important; min-height: 0 !important;
    padding: 0 16px !important;
    display: flex; align-items: center;
}
/* The dropdown's visible box is the bordered div two levels inside stSelectbox */
.st-key-import_row [data-testid="stSelectbox"] > div > div { height: var(--row-h) !important; align-items: center; }
.st-key-import_row [data-testid="stSelectbox"] input { height: 100%; }
.st-key-import_row .stButton > button { box-sizing: border-box; height: var(--row-h) !important; }
/* Streamlit's built-in styles win otherwise, hence the !important above */

/* ---------- Loading overlay: dim the page and show a centred spinner while the app runs ---------- */
/* Streamlit shows stStatusWidget only while a script is running. The 0.4 s delay
   means quick reruns (a click on a checkbox) do not flash the overlay. */
.stApp::before, .stApp::after {
    content: ""; position: fixed; z-index: 999990;
    opacity: 0; pointer-events: none; transition: opacity 0.15s;
}
.stApp::before { inset: 0; background: rgba(10, 10, 10, 0.55); }
.stApp::after {
    top: 50%; left: 50%; width: 44px; height: 44px; margin: -22px 0 0 -22px;
    border: 3px solid rgba(255, 255, 255, 0.15); border-top-color: #FAFAFA; border-radius: 50%;
    animation: dms-spin 0.8s linear infinite;
}
body:has([data-testid="stStatusWidget"]) .stApp::before,
body:has([data-testid="stStatusWidget"]) .stApp::after {
    opacity: 1; pointer-events: auto; transition: opacity 0.2s 0.4s;
}
@keyframes dms-spin { to { transform: rotate(360deg); } }
hr { border-color: var(--line) !important; }

/* ---------- Empty state ---------- */
.empty-state { padding: 56px 32px; margin: 18px 0; text-align: left; }
.empty-state .title { font-size: 1.35rem; font-weight: 600; letter-spacing: -0.03em; color: var(--fg); margin-bottom: 8px; }
.empty-state .desc { color: var(--muted-fg); font-size: 0.95rem; max-width: 56ch; }

@media (max-width: 760px) {
    :root { --gutter: 1rem; }
    [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] { border-right: 0; border-bottom: 1px dashed var(--guide); }
}
@media (prefers-reduced-motion: reduce) {
    .stApp * { transition: none !important; animation: none !important; }
}
</style>
""".replace("CORNER_PLUSES", _CORNER_PLUSES)
    .replace("EDGE_PLUSES", _EDGE_PLUSES)
    .replace("DASH_H", _DASH_H)
)


# ---------- HTML helpers ----------
def inject_css() -> None:
    """Render the global stylesheet — call once at the top of the app."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str, specimen: str | None, dims: str | None) -> None:
    """Title + description on the left, current dataset badge on the right."""
    if specimen:
        status = (
            f'<span class="badge badge-ok"><span class="dot"></span>{html.escape(specimen)}'
            f'<span class="num">{html.escape(dims or "")}</span></span>'
        )
    else:
        status = (
            '<span class="badge badge-warn"><span class="dot"></span>Aucun jeu de données</span>'
        )
    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <h1>{html.escape(title)}</h1>
                <p>{html.escape(subtitle)}</p>
            </div>
            {status}
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str) -> None:
    """Render a small section title."""
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>', unsafe_allow_html=True)


def empty_state(title: str, desc: str) -> None:
    """Show a framed placeholder box when there is nothing to display yet."""
    st.markdown(
        f"""
        <div class="empty-state">
            <div class="title">{html.escape(title)}</div>
            <div class="desc">{html.escape(desc)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge(text: str, kind: str = "info") -> str:
    """Return the HTML for a coloured status badge (kind: info, ok, warn...)."""
    return f'<span class="badge badge-{kind}"><span class="dot"></span>{html.escape(text)}</span>'
