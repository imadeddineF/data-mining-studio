"""Data Mining Studio: the Streamlit entry point (run with `make run`)."""

from __future__ import annotations

import streamlit as st

# One module per tab (regression.py is opened from inside the supervised tab)
from src.pages import classification, clustering, preprocessing, supervised
from src.core.styles import inject_css, page_header
from src.core.utils import MNIST_FULL_SAMPLE, ensure_state, rust_backend


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
# Must be the first Streamlit command of the page
st.set_page_config(
    page_title="Data Mining Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_css()  # load the custom theme
ensure_state()  # create the shared variables (dataset, history...)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """Draw the header, then the four tabs."""
    df = st.session_state.df  # current dataset, None until one is loaded

    # Header: title, plus the name and size of the loaded dataset
    page_header(
        title="Data Mining Studio",
        subtitle="Prétraitement, clustering, puis k-NN, Naive Bayes, arbres de décision et régression linéaire codés à la main (TP 1 à 4).",
        specimen=(st.session_state.source_name or "dataset") if df is not None else None,
        dims=f"{len(df)}x{df.shape[1]}" if df is not None else None,
    )

    use_rust = False
    if rust_backend is not None:
        engine = st.radio(
            "Moteur de calcul",
            ["Python", "Rust"],
            horizontal=True,
            key="compute_engine",
            help="Utilisé pour le clustering et les algorithmes des TP. CART utilise scikit-learn.",
        )
        use_rust = engine == "Rust"
    ready = True
    if use_rust:
        try:
            rust_backend.library()
        except OSError:
            st.warning(
                "Compilez le moteur Rust depuis la racine du projet, puis relancez l’application."
            )
            st.code("cargo build --release --manifest-path rust/Cargo.toml", language="bash")
            ready = False

    full_mnist = st.session_state.source_name == MNIST_FULL_SAMPLE
    if full_mnist and not use_rust:
        st.info(
            "Pour les algorithmes des TP sur MNIST complet, sélectionnez Rust. "
            "En Python, utilisez l’échantillon de 2 000 lignes."
        )

    tab_pre, tab_clu, tab_sup, tab_cla = st.tabs(
        [
            "Prétraitement",
            "Clustering",
            "Supervisé · TP 1-4",
            "Classification (scikit-learn)",
        ]
    )

    # Each module draws its own tab
    with tab_pre:
        preprocessing.render()
    with tab_clu:
        if ready and (
            not full_mnist
            or (
                use_rust
                and st.checkbox("Activer le clustering sur MNIST complet", key="mnist_clustering")
            )
        ):
            clustering.render(use_rust=use_rust)
    with tab_sup:
        if ready and (
            not full_mnist
            or (
                use_rust
                and st.checkbox("Activer les TP supervisés sur MNIST complet", key="mnist_supervised")
            )
        ):
            supervised.render(use_rust=use_rust)
    with tab_cla:
        classification.render()


if __name__ == "__main__":
    main()
