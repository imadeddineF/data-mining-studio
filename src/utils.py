"""Shared utilities: data loading (CSV/Excel/JSON/Parquet/ARFF), session state, plot theming."""

from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ---------------------------------------------------------------------------
# Plotly theme — dark frame: blue accent first, then greys, then a few hues
# ---------------------------------------------------------------------------
PLOTLY_TEMPLATE = "plotly_dark"
PALETTE = [
    "#3B82F6",  # blue-500 (accent)
    "#E5E5E5",  # neutral-200
    "#737373",  # neutral-500
    "#93C5FD",  # blue-300
    "#1D4ED8",  # blue-700
    "#F59E0B",  # amber-500
    "#10B981",  # emerald-500
    "#A855F7",  # purple-500
]
SEQ_SCALE = ["#0A0A0A", "#1E3A8A", "#3B82F6", "#BFDBFE"]
DIV_SCALE = ["#3B82F6", "#171717", "#F59E0B"]
INK = "#FAFAFA"
GRID = "rgba(255,255,255,0.06)"


def style_fig(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=height,
        margin=dict(l=16, r=16, t=36, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Geist, sans-serif", size=12, color="#A1A1A1"),
        title_font=dict(family="Geist, sans-serif", size=14, color=INK),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#D4D4D4")),
        colorway=PALETTE,
        hoverlabel=dict(font_family="Geist, sans-serif", bgcolor="#141414", bordercolor="#262626", font_color=INK),
        modebar=dict(bgcolor="rgba(0,0,0,0)", color="#737373", activecolor="#FAFAFA"),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="#262626", linecolor="#262626",
                     tickfont=dict(size=11, color="#737373"))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#262626", linecolor="#262626",
                     tickfont=dict(size=11, color="#737373"))
    return fig


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
def ensure_state() -> None:
    """Initialise expected session-state keys on first render."""
    defaults: dict[str, Any] = {
        "raw_df": None,        # Original loaded DataFrame
        "df": None,            # Working DataFrame (after preprocessing)
        "source_name": None,   # File or sample name
        "history": [],         # Log of preprocessing steps applied
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def log_step(message: str) -> None:
    st.session_state.history.append(message)


def reset_working_df() -> None:
    if st.session_state.raw_df is not None:
        st.session_state.df = st.session_state.raw_df.copy()
        st.session_state.history = []


# ---------------------------------------------------------------------------
# ARFF reader (Weka format)
# ---------------------------------------------------------------------------
_ATTR_RE = re.compile(
    r"^@\s*attribute\s+(\S+|'[^']*'|\"[^\"]*\")\s+(.*)$", re.IGNORECASE
)


def _unquote(value: str) -> str:
    """Strip surrounding single/double quotes:  'young'  ->  young"""
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1]
    return value.strip()


def load_arff(source) -> pd.DataFrame:
    """Read a Weka ARFF file.

    Accepts either a file-like object (with .read()) or a path-like object.
    """
    if hasattr(source, "read"):
        text = source.read()
        if isinstance(text, bytes):
            text = text.decode("utf-8", errors="replace")
    else:
        with open(source, "rb") as f:
            text = f.read().decode("utf-8", errors="replace")

    columns: list[str] = []
    numeric: list[bool] = []
    rows: list[list[str]] = []
    in_data = False

    for raw in text.splitlines():
        line = re.sub(r"\s*%.*$", "", raw).strip()   # drop comments
        if not line:
            continue
        if line.lower().startswith("@relation"):
            continue
        if line.lower().startswith("@attribute"):
            m = _ATTR_RE.match(line)
            if m:
                columns.append(_unquote(m.group(1)))
                numeric.append(bool(re.match(r"^(real|numeric|integer)\b", m.group(2).strip(), re.I)))
            continue
        if line.lower().startswith("@data"):
            in_data = True
            continue
        if in_data and not line.startswith("@"):
            rows.append([_unquote(v) for v in line.split(",")])

    if not columns:
        raise ValueError("Fichier ARFF invalide : aucune déclaration @attribute.")

    width = len(columns)
    rows = [r + [""] * (width - len(r)) if len(r) < width else r[:width] for r in rows]

    df = pd.DataFrame(rows, columns=columns)
    for col, is_num in zip(columns, numeric):
        df[col] = df[col].replace({"?": np.nan, "": np.nan})
        if is_num:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = pd.Categorical(df[col].astype(object))
    return df


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_uploaded_file(file) -> pd.DataFrame:
    """Read an uploaded file; supports csv, tsv, xls(x), json, parquet, arff."""
    name = file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file)
    if name.endswith(".tsv") or name.endswith(".txt"):
        return pd.read_csv(file, sep="\t")
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(file)
    if name.endswith(".json"):
        return pd.read_json(file)
    if name.endswith(".parquet"):
        return pd.read_parquet(file)
    if name.endswith(".arff"):
        return load_arff(file)
    raise ValueError(f"Unsupported file type: {file.name}")


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SAMPLES = {
    # Classic sklearn benchmarks
    "Iris": "iris",
    "Wine": "wine",
    "Breast Cancer": "breast_cancer",
    "Diabetes": "diabetes",
    # TP1 benchmarks shipped as Weka ARFF files (data/arff/)
    "Contact Lenses (ARFF)": "arff:contact-lenses.arff",
    "Diabetes (ARFF)": "arff:diabetes.arff",
    "Hepatitis (ARFF)": "arff:hepatitisequilibre.arff",
    "Lymphography (ARFF)": "arff:lymph.arff",
    "Hypothyroid (ARFF)": "arff:hypothyroid.arff",
}


def load_sample(name: str) -> pd.DataFrame:
    """Load a built-in sklearn dataset or a bundled ARFF file."""
    key = SAMPLES[name]
    if key.startswith("arff:"):
        with open(DATA_DIR / "arff" / key.split(":", 1)[1], "rb") as fh:
            return load_arff(fh)

    from sklearn import datasets

    if key == "iris":
        d = datasets.load_iris(as_frame=True)
    elif key == "wine":
        d = datasets.load_wine(as_frame=True)
    elif key == "breast_cancer":
        d = datasets.load_breast_cancer(as_frame=True)
    elif key == "diabetes":
        d = datasets.load_diabetes(as_frame=True)
    else:
        raise ValueError(name)

    df = d.frame.copy()
    if "target" in df.columns and hasattr(d, "target_names") and getattr(d, "target_names", None) is not None:
        try:
            df["target"] = pd.Categorical.from_codes(df["target"].astype(int), categories=list(d.target_names))
        except (ValueError, TypeError):
            pass
    return df


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    buf = BytesIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
def numeric_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=[np.number]).columns.tolist()


def categorical_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(exclude=[np.number]).columns.tolist()


def human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"
