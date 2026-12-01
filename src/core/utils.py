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

try:
    import rust.backend as rust_backend
except ModuleNotFoundError as exc:
    if exc.name not in {"rust", "rust.backend"}:
        raise
    rust_backend = None


# ---------- Plotly theme ----------
# Colours match the dark app frame: blue accent first, then greys, then a few hues.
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
# Colour scales for heatmaps: sequential (low to high) and diverging (around zero).
SEQ_SCALE = ["#0A0A0A", "#1E3A8A", "#3B82F6", "#BFDBFE"]
DIV_SCALE = ["#3B82F6", "#171717", "#F59E0B"]
INK = "#FAFAFA"
GRID = "rgba(255,255,255,0.06)"


def style_fig(fig: go.Figure, height: int = 420) -> go.Figure:
    """Apply the app's dark theme to a Plotly figure and return it."""
    # Transparent backgrounds so the chart blends into the page.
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
        hoverlabel=dict(
            font_family="Geist, sans-serif",
            bgcolor="#141414",
            bordercolor="#262626",
            font_color=INK,
        ),
        modebar=dict(bgcolor="rgba(0,0,0,0)", color="#737373", activecolor="#FAFAFA"),
    )
    fig.update_xaxes(
        gridcolor=GRID,
        zerolinecolor="#262626",
        linecolor="#262626",
        tickfont=dict(size=11, color="#737373"),
    )
    fig.update_yaxes(
        gridcolor=GRID,
        zerolinecolor="#262626",
        linecolor="#262626",
        tickfont=dict(size=11, color="#737373"),
    )
    return fig


# ---------- Session state ----------
def ensure_state() -> None:
    """Initialise expected session-state keys on first render."""
    defaults: dict[str, Any] = {
        "raw_df": None,  # Original loaded DataFrame
        "df": None,  # Working DataFrame (after preprocessing)
        "source_name": None,  # File or sample name
        "history": [],  # Log of preprocessing steps applied
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def log_step(message: str) -> None:
    """Record a preprocessing step in the history log."""
    st.session_state.history.append(message)


def reset_working_df() -> None:
    """Undo all preprocessing: restore the original data and clear the history."""
    if st.session_state.raw_df is not None:
        st.session_state.df = st.session_state.raw_df.copy()
        st.session_state.history = []


# ---------- ARFF reader (Weka format) ----------
# Matches an "@attribute <name> <type>" line (kept for reference; read_arff uses its own regex).
_ATTR_RE = re.compile(r"^@\s*attribute\s+(\S+|'[^']*'|\"[^\"]*\")\s+(.*)$", re.IGNORECASE)


def load_arff(source) -> pd.DataFrame:
    """Read an ARFF file from an open file or a path and return a DataFrame."""
    if hasattr(source, "read"):
        text = source.read()
    else:
        text = Path(source).read_bytes()
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return read_arff(text)


# ---------- Data loading ----------
def load_uploaded_file(file) -> pd.DataFrame:
    """Read an uploaded file; supports csv, tsv, xls(x), json, parquet, arff."""
    # Pick the reader from the file extension.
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


def read_arff(text: str) -> pd.DataFrame:
    """Parse a dense ARFF file (Weka / OpenML format).

    Numeric attributes become floats, nominal ones ({a,b,c}) become
    categories, and '?' is read as missing. Sparse ARFF is not supported.
    """
    import re
    from io import StringIO

    names: list[str] = []
    nominal: dict[str, list[str]] = {}
    attr_re = re.compile(r"@attribute\s+('[^']*'|\"[^\"]*\"|\S+)\s+(.+)", re.I)

    # Header: collect column names and the allowed values of nominal columns.
    lines = text.splitlines()
    data_start = None
    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        low = line.lower()
        if low.startswith("@data"):
            data_start = i + 1
            break
        m = attr_re.match(line)
        if m:
            # Strip quotes so names like 'on thyroxine' stay unique.
            attr = m.group(1).strip("'\"")
            kind = m.group(2).strip()
            names.append(attr)
            if kind.startswith("{"):
                nominal[attr] = [v.strip().strip("'\"") for v in kind.strip("{}").split(",")]
    if data_start is None or not names:
        raise ValueError("Fichier ARFF invalide : section @ATTRIBUTE ou @DATA introuvable.")

    # Data section: parse the rows as CSV; "?" means missing.
    body = "\n".join(lines[data_start:])
    if body.lstrip().startswith("{"):
        raise ValueError("Le format ARFF creux (sparse) n'est pas pris en charge.")

    df = pd.read_csv(
        StringIO(body),
        header=None,
        names=names,
        na_values="?",
        comment="%",
        quotechar="'",
        skipinitialspace=True,
        dtype={n: str for n in nominal},
    )
    # Nominal columns become categoricals with the declared categories.
    for col, cats in nominal.items():
        df[col] = pd.Categorical(df[col].str.strip(), categories=cats)
    return df


# ---------- Sample datasets ----------
# Bundled data lives in <project>/data.
DATA_DIR = Path(__file__).resolve().parents[2] / "data"  # project_root/data
MNIST_FILE = DATA_DIR / "dataset_554.arff"
MNIST_ROWS = 2000  # rows sampled from MNIST to keep the app fast
MNIST_FULL_SAMPLE = "MNIST — fichier ARFF complet (70 000 lignes)"


@st.cache_data(show_spinner="Lecture de MNIST (70 000 lignes)…")
def _load_mnist_full() -> pd.DataFrame:
    """Read the full MNIST ARFF file once and cache it."""
    return read_arff(MNIST_FILE.read_text())


# Display name -> loader key used by load_sample.
SAMPLES = {
    # Classic sklearn benchmarks
    "Iris": "iris",
    "Wine": "wine",
    "Breast Cancer": "breast_cancer",
    "Diabetes": "diabetes",
    "Diabetes — régression (TP4)": "diabetes_reg",
    # TP1 benchmarks shipped as Weka ARFF files (data/arff/)
    "Contact Lenses (ARFF)": "arff:contact-lenses.arff",
    "Diabetes (ARFF)": "arff:diabetes.arff",
    "Hepatitis (ARFF)": "arff:hepatitisequilibre.arff",
    "Lymphography (ARFF)": "arff:lymph.arff",
    "Hypothyroid (ARFF)": "arff:hypothyroid.arff",
}
# Add every CSV from data/tp, and MNIST if its file is present.
TP_DIR = DATA_DIR / "tp"
SMS_FILE = TP_DIR / "SMSSpamCollection.tsv"
for _f in sorted(TP_DIR.glob("*")):
    if _f.suffix.lower() == ".csv":
        SAMPLES[f"TP · {_f.name}"] = f"file:{_f}"
if MNIST_FILE.exists():
    SAMPLES[f"MNIST — chiffres manuscrits ({MNIST_ROWS} lignes)"] = "mnist"
    SAMPLES[MNIST_FULL_SAMPLE] = "mnist_full"


def load_sample(name: str) -> pd.DataFrame:
    """Load a built-in sklearn dataset or a bundled ARFF file."""
    key = SAMPLES[name]
    if key == "mnist_full":
        return _load_mnist_full()

    # Bundled ARFF files from data/arff.
    if key.startswith("arff:"):
        with open(DATA_DIR / "arff" / key.split(":", 1)[1], "rb") as fh:
            return load_arff(fh)

    from sklearn import datasets  # imported here because it is slow to load

    if key.startswith("file:"):
        path = Path(key[5:])
        if path.suffix.lower() == ".arff":
            return read_arff(path.read_text(encoding="utf-8", errors="replace"))
        return pd.read_csv(path)
    if key == "mnist":
        # 70 000 x 785 is too big for the from-scratch algorithms; a fixed
        # random sample keeps every tab responsive and results reproducible.
        full = _load_mnist_full()
        return full.sample(n=MNIST_ROWS, random_state=42).reset_index(drop=True)
    if key == "iris":
        d = datasets.load_iris(as_frame=True)
    elif key == "wine":
        d = datasets.load_wine(as_frame=True)
    elif key == "breast_cancer":
        d = datasets.load_breast_cancer(as_frame=True)
    elif key == "diabetes_reg":
        # TP4: unscaled values (age in years, BMI in kg/m²), continuous target
        return datasets.load_diabetes(as_frame=True, scaled=False).frame.copy()
    elif key == "diabetes":
        d = datasets.load_diabetes(as_frame=True)
    else:
        raise ValueError(name)

    # Replace numeric class codes with readable class names when available.
    df = d.frame.copy()
    if (
        "target" in df.columns
        and hasattr(d, "target_names")
        and getattr(d, "target_names", None) is not None
    ):
        try:
            df["target"] = pd.Categorical.from_codes(
                df["target"].astype(int), categories=list(d.target_names)
            )
        except (ValueError, TypeError):
            pass
    return df


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Return the DataFrame as CSV bytes, ready for a download button."""
    buf = BytesIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


# ---------- Small helpers ----------
def numeric_columns(df: pd.DataFrame) -> list[str]:
    """List the numeric column names."""
    return df.select_dtypes(include=[np.number]).columns.tolist()


def categorical_columns(df: pd.DataFrame) -> list[str]:
    """List the non-numeric column names."""
    return df.select_dtypes(exclude=[np.number]).columns.tolist()


def human_size(n: int) -> str:
    """Format a byte count as a readable size, e.g. 2.3 MB."""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"
