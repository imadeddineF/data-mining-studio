"""Volet 2 — Clustering.

Implements K-Means and K-Medoids from scratch (per the project specification),
plus the elbow method, silhouette scoring, and a 2D PCA projection.
"""

# ---------- Imports ----------
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from ..algorithms.kmeans import kmeans
from ..algorithms.kmedoids import kmedoids
from ..core.styles import section, empty_state
from ..core.utils import INK, PALETTE, numeric_columns, style_fig
from ..core.utils import rust_backend as backend


# ---------- Existing groups ----------
# Column names that usually hold the answer (the class of each row)
LABEL_NAMES = {"target", "class", "classe", "species", "outcome", "label", "y", "cluster", "group"}


def _find_existing_groups(df: pd.DataFrame) -> str | None:
    """Return the column that already splits the rows into groups (e.g. 'class'), or None."""
    # First choice: a column with a typical label name
    for col in df.columns:
        if str(col).strip().lower() in LABEL_NAMES and 2 <= df[col].nunique() <= 20:
            return col
    # Otherwise: the last column, if it is text with only a few distinct values
    last = df.columns[-1]
    if not pd.api.types.is_numeric_dtype(df[last]) and 2 <= df[last].nunique() <= 20:
        return last
    return None


# ---------- Charts ----------
def _elbow_chart(X: np.ndarray, k_max: int, fit) -> go.Figure:
    """Plot inertia and silhouette for k = 2..k_max to help pick k."""
    ks = list(range(2, k_max + 1))
    inertias, sils = [], []
    for k in ks:
        res = fit(X, k)
        inertias.append(res.inertia)
        try:
            sils.append(silhouette_score(X, res.labels))
        except Exception:
            # Silhouette fails when a run ends with a single cluster
            sils.append(np.nan)

    # Two y-axes: inertia on the left, silhouette on the right
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ks,
            y=inertias,
            mode="lines+markers",
            name="Inertie",
            line=dict(color=PALETTE[0], width=2.5),
            marker=dict(size=9),
            yaxis="y1",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ks,
            y=sils,
            mode="lines+markers",
            name="Silhouette",
            line=dict(color=PALETTE[1], width=2, dash="dot"),
            marker=dict(size=8),
            yaxis="y2",
        )
    )
    fig.update_layout(
        xaxis=dict(title="k (nombre de clusters)", dtick=1),
        yaxis=dict(title="Inertie (within-cluster sum of squares)"),
        yaxis2=dict(title="Silhouette", overlaying="y", side="right", range=[-0.1, 1]),
        legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center"),
    )
    return style_fig(fig, 400)


def _projection_chart(
    X: np.ndarray, labels: np.ndarray, centers: np.ndarray | None, names: list[str] | None = None
) -> go.Figure:
    """Scatter the clusters in 2D (PCA if more than 2 features) with their centers.

    `names` gives a legend label per group; by default groups are called "Cluster i".
    """
    # Reduce to 2 dimensions with PCA so any dataset can be plotted
    if X.shape[1] > 2:
        pca = PCA(n_components=2, random_state=42)
        X2 = pca.fit_transform(X)
        if centers is not None and len(centers):
            C2 = pca.transform(centers)
        else:
            C2 = None
        ev = pca.explained_variance_ratio_ * 100
        x_title, y_title = f"PC1 ({ev[0]:.1f}%)", f"PC2 ({ev[1]:.1f}%)"
    else:
        X2 = X
        C2 = centers
        x_title, y_title = "x₁", "x₂"

    # One trace per cluster so each gets its own color and legend entry
    fig = go.Figure()
    for k in np.unique(labels):
        mask = labels == k
        fig.add_trace(
            go.Scatter(
                x=X2[mask, 0],
                y=X2[mask, 1],
                mode="markers",
                marker=dict(
                    size=9,
                    color=PALETTE[int(k) % len(PALETTE)],
                    line=dict(width=0.6, color="#FFFFFF"),
                    opacity=0.85,
                ),
                name=names[int(k)] if names else f"Cluster {int(k)}",
            )
        )
    if C2 is not None and len(C2):
        fig.add_trace(
            go.Scatter(
                x=C2[:, 0],
                y=C2[:, 1],
                mode="markers",
                marker=dict(size=16, color=INK, symbol="x-thin", line=dict(width=3, color=INK)),
                name="Centroïdes",
            )
        )
    fig.update_layout(
        xaxis_title=x_title,
        yaxis_title=y_title,
        legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"),
    )
    return style_fig(fig, 520)


# ---------- Streamlit UI ----------
def render(*, use_rust: bool = False) -> None:
    """Render the clustering tab."""
    if st.session_state.df is None:
        empty_state(
            "Rien à regrouper pour l'instant",
            "Chargez un jeu de données dans l'onglet Prétraitement, puis revenez ici.",
        )
        return

    df: pd.DataFrame = st.session_state.df
    num_cols = numeric_columns(df)
    if len(num_cols) < 2:
        st.warning("Le clustering nécessite au moins 2 colonnes numériques.")
        return

    # Does the dataset already say which group each row belongs to?
    group_col = _find_existing_groups(df)
    n_groups = df[group_col].nunique() if group_col is not None else 3
    # The label must not be used as an input, otherwise the algorithm is given the answer
    feature_cols = [c for c in num_cols if c != group_col]

    section("Configuration")
    cols = st.columns([1.2, 1, 1, 1])
    with cols[0]:
        features = st.multiselect(
            "Variables", feature_cols, default=feature_cols, key="clu_features"
        )
    with cols[1]:
        algo = st.selectbox("Algorithme", ["K-Means", "K-Medoids"], key="clu_algo")
    with cols[2]:
        k = st.number_input(
            "k", min_value=2, max_value=15, value=min(int(n_groups), 15), step=1, key="clu_k"
        )
    with cols[3]:
        seed = st.number_input("Random state", min_value=0, value=42, step=1, key="clu_seed")

    if not features or len(features) < 2:
        st.info("Sélectionnez au moins 2 variables pour exécuter le clustering.")
        return

    # Drop rows with missing values; the algorithms need a full numeric matrix
    X = df[features].dropna().to_numpy(dtype=float)
    # Guard: the K-Medoids nxn distance matrix gets too big past ~6000 rows
    if not use_rust and algo == "K-Medoids" and len(X) > 6000:
        st.error(
            f"K-Medoids calcule une matrice de distances {len(X)}x{len(X)} : "
            "trop grande. Utilisez K-Means ou un échantillon de 6 000 lignes maximum."
        )
        return
    if len(X) < k:
        st.error(f"Pas assez d'échantillons ({len(X)}) pour k={k}.")
        return

    # Rows kept in X (no missing values), so the real groups line up with X
    kept_rows = df[features].dropna().index
    true_groups = None
    if group_col is not None:
        true_groups = df.loc[kept_rows, group_col].astype(str)
        group_names = sorted(true_groups.unique())
        section("Données déjà regroupées")
        st.info(
            f"Ces données sont **déjà regroupées** : la colonne « {group_col} » répartit les "
            f"lignes en **{len(group_names)} groupes**. Le graphique ci-dessous les montre tels "
            "quels. Le clustering est quand même lancé plus bas, comme une autre méthode : il "
            f"ignore « {group_col} », cherche ses propres groupes, puis on compare les deux."
        )
        codes = true_groups.map({name: i for i, name in enumerate(group_names)}).to_numpy()
        st.plotly_chart(
            _projection_chart(X, codes, None, names=group_names), use_container_width=True
        )

    fit_means, fit_medoids = (backend.kmeans, backend.kmedoids) if use_rust else (kmeans, kmedoids)
    fit = fit_means if algo == "K-Means" else fit_medoids
    diagnostic_rows = None
    if use_rust and len(X) > 2000:
        diagnostic_rows = np.random.default_rng(int(seed)).choice(len(X), 2000, replace=False)

    # Elbow curve to help choose k
    section("Méthode du coude (Elbow)")
    k_max = st.slider("k maximum testé", 3, 12, 8, key="clu_elbow_k")
    with st.spinner("Calcul de la courbe d'Elbow…"):
        elbow_data = X if diagnostic_rows is None else X[diagnostic_rows]
        st.plotly_chart(_elbow_chart(elbow_data, k_max, fit), use_container_width=True)
    if diagnostic_rows is not None:
        st.caption("Coude et silhouette estimés sur 2 000 lignes. Le modèle final utilise toutes les lignes.")
    st.caption(
        "L'inertie (gauche) doit décroître ; le « coude » est le k où la décroissance "
        "ralentit. La silhouette (droite) doit être maximisée."
    )

    # Run the chosen algorithm with the chosen k
    section(f"Exécution — {algo} (k = {k})")
    with st.spinner(f"{algo} en cours…"):
        res = fit(X, k, random_state=int(seed))

    try:
        sil = (
            silhouette_score(X, res.labels)
            if diagnostic_rows is None
            else silhouette_score(X[diagnostic_rows], res.labels[diagnostic_rows])
        )
    except Exception:
        sil = float("nan")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Silhouette", f"{sil:.4f}")
    m2.metric("Inertie", f"{res.inertia:,.2f}")
    m3.metric("Itérations", res.n_iter)
    m4.metric("Échantillons", f"{len(X):,}")

    section("Projection 2D")
    st.plotly_chart(_projection_chart(X, res.labels, res.centers), use_container_width=True)

    section("Distribution des clusters")
    counts = pd.Series(res.labels).value_counts().sort_index()
    counts.index = [f"Cluster {i}" for i in counts.index]
    fig = px.bar(
        x=counts.index,
        y=counts.values,
        color=counts.index,
        color_discrete_sequence=PALETTE,
        labels={"x": "Cluster", "y": "Effectif"},
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(style_fig(fig, 320), use_container_width=True)

    # Compare with the groups that were already in the data
    if true_groups is not None:
        section(f"Comparaison avec « {group_col} »")
        ari = adjusted_rand_score(true_groups, res.labels)
        st.metric("Adjusted Rand Index", f"{ari:.3f}")
        st.caption(
            "1 = le clustering retrouve exactement les groupes d'origine ; "
            "0 = pas mieux qu'un tirage au hasard. Les numéros de cluster sont arbitraires : "
            "seul compte quelles lignes se retrouvent ensemble."
        )
        table = pd.crosstab(
            true_groups.to_numpy(), res.labels, rownames=[group_col], colnames=["Cluster"]
        )
        st.dataframe(table, use_container_width=True)

    # Mean of each feature per cluster
    with st.expander("Statistiques par cluster", expanded=False):
        df_clust = df[features].dropna().copy()
        df_clust["cluster"] = res.labels
        st.dataframe(df_clust.groupby("cluster").mean().round(3), use_container_width=True)
