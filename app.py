"""Data Mining Studio — Streamlit entry point.

Mini-projet : Fouille de Données 1 — Faculté d'Informatique 2025-2026.
Three coordinated tabs cover the full pipeline:
    1. Prétraitement   — import, explore, clean, normalise, visualise
    2. Clustering      — K-Means / K-Medoids + Elbow + Silhouette + 2D projection
    3. Classification  — train/test split, models, confusion matrix, metrics
"""

from __future__ import annotations

import streamlit as st

from src import classification, clustering, preprocessing, supervised
from src.styles import inject_css, page_header
from src.utils import ensure_state


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Data Mining Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_css()
ensure_state()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    df = st.session_state.df
    page_header(
        title="Data Mining Studio",
        subtitle="Prétraitement, clustering, puis k-NN, Naive Bayes, arbres de décision et régression linéaire codés à la main (TP 1 à 4).",
        specimen=(st.session_state.source_name or "dataset") if df is not None else None,
        dims=f"{len(df)}×{df.shape[1]}" if df is not None else None,
    )

    tab_pre, tab_clu, tab_sup, tab_cla = st.tabs([
        "Prétraitement",
        "Clustering",
        "Supervisé · TP 1–4",
        "Classification (scikit-learn)",
    ])

    with tab_pre:
        preprocessing.render()
    with tab_clu:
        clustering.render()
    with tab_sup:
        supervised.render()
    with tab_cla:
        classification.render()


if __name__ == "__main__":
    main()
