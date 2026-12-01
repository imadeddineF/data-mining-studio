"""Sub-mode "Régression linéaire · TP4" of the supervised tab.

Simple regression  Y = aX + b  and multiple regression  Y = b0 + Σ bj·Xj,
both by ordinary least squares (src/algorithms/, numpy only), then
evaluated with regression metrics (MAE, MSE, RMSE, R²) and — as the TP asks —
with classification metrics after cutting the target at the training median.
"""

from __future__ import annotations

# ---------- Imports ----------
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ..algorithms.common import train_test_split, zscore, evaluate
from ..algorithms.linear_regression import ols_simple, ols_multiple, regression_metrics
from ..core.styles import section
from ..core.utils import PALETTE, style_fig
from ..core.utils import rust_backend as backend


# ---------- Helpers ----------
def _numeric(df: pd.DataFrame) -> list[str]:
    """Return numeric columns, skipping categorical ones."""
    return [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not isinstance(df[c].dtype, pd.CategoricalDtype)
    ]


def _reg_metrics_row(m: dict) -> None:
    """Show R², RMSE, MAE and MSE side by side."""
    c = st.columns(4)
    c[0].metric("R²", f"{m['R²']:.3f}")
    c[1].metric("RMSE", f"{m['RMSE']:.2f}")
    c[2].metric("MAE", f"{m['MAE']:.2f}")
    c[3].metric("MSE", f"{m['MSE']:.1f}")


def _actual_vs_pred(y: np.ndarray, y_hat: np.ndarray, key: str, title: str) -> None:
    """Plot real vs predicted values with the y = x reference line."""
    lo, hi = float(min(y.min(), y_hat.min())), float(max(y.max(), y_hat.max()))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y, y=y_hat, mode="markers", name="Test", marker=dict(color=PALETTE[0], opacity=0.75)
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="Prédiction parfaite",
            line=dict(color=PALETTE[1], dash="dash"),
        )
    )
    fig.update_layout(title=title, xaxis_title="Valeur réelle", yaxis_title="Valeur prédite")
    st.plotly_chart(style_fig(fig, 380), use_container_width=True, key=key)


# ---------- UI ----------
def render(df: pd.DataFrame, *, use_rust: bool = False) -> None:
    """Draw the TP4 regression sub-tab (simple, multiple, evaluation)."""
    # Reuse the results table from the supervised tab
    from .supervised import _results_block

    num = _numeric(df)
    if len(num) < 2:
        st.info(
            "La régression a besoin d'une cible numérique et d'au moins une variable numérique. "
            "Essayez le jeu « Diabetes — régression (TP4) » dans l'onglet Prétraitement."
        )
        return

    section("Configuration")
    c = st.columns([1, 2, 1, 1])
    default_t = num.index("target") if "target" in num else len(num) - 1
    target = c[0].selectbox("Cible (Y, numérique)", num, index=default_t, key="reg_target")
    pool = [x for x in num if x != target]
    features = c[1].multiselect(
        "Variables explicatives (X)", pool, default=pool, key="reg_features"
    )
    test_ratio = c[2].slider("Part de test", 0.1, 0.5, 0.2, 0.05, key="reg_test")
    seed = int(c[3].number_input("Graine (seed)", 0, 10_000, 43, key="reg_seed"))
    if not features:
        st.info("Choisissez au moins une variable explicative.")
        return

    # Keep complete rows only, then split train/test with our own numpy split
    data = df[features + [target]].dropna().reset_index(drop=True)
    if len(data) < 10:
        st.error("Pas assez de lignes complètes pour la régression.")
        return
    simple = backend.ols_simple if use_rust else ols_simple
    multiple = backend.ols_multiple if use_rust else ols_multiple
    metrics = backend.regression_metrics if use_rust else regression_metrics
    normalize = backend.zscore if use_rust else zscore
    assess = backend.evaluate if use_rust else evaluate
    tr, te = train_test_split(len(data), test_ratio, seed)
    X, y = data[features].to_numpy(float), data[target].to_numpy(float)
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
    st.caption(
        f"{len(tr)} exemples d'apprentissage · {len(te)} de test · "
        f"{len(df) - len(data)} lignes incomplètes ignorées."
    )

    # Correlations are measured on the training part only
    corr = pd.Series({f: np.corrcoef(Xtr[:, j], ytr)[0, 1] for j, f in enumerate(features)}).fillna(
        0
    )

    t_expl, t_simple, t_multi, t_cmp = st.tabs(
        ["Exploration", "Régression simple", "Régression multiple", "Évaluation & comparaison"]
    )

    # ---------- Exploration tab ----------
    with t_expl:
        section(f"Corrélation de chaque variable avec « {target} »")
        s = corr.sort_values()
        fig = go.Figure(
            go.Bar(
                x=s.values,
                y=s.index,
                orientation="h",
                marker_color=[PALETTE[0] if v > 0 else PALETTE[1] for v in s.values],
            )
        )
        fig.update_layout(xaxis_title="r de Pearson (apprentissage)", xaxis_range=[-1, 1])
        st.plotly_chart(
            style_fig(fig, max(260, 26 * len(s))), use_container_width=True, key="reg_corr"
        )
        section("Statistiques descriptives")
        st.dataframe(
            data.agg(["mean", "median", "std", "min", "max"]).T.round(3), use_container_width=True
        )

    # ---------- Simple regression tab ----------
    with t_simple:
        st.markdown(
            "**Principe.** Une seule variable explicative : **Y = aX + b**, avec a la pente et b "
            "l'ordonnée à l'origine. Moindres carrés : **a = cov(X, Y) / var(X)**, **b = Ȳ - a·X̄**."
        )
        # Default X = the variable most correlated with the target
        best = corr.abs().idxmax()
        xname = st.selectbox(
            "Variable X",
            features,
            index=features.index(best),
            key="reg_x",
            help="Par défaut : la variable la plus corrélée à la cible.",
        )
        j = features.index(xname)
        a, b = simple(Xtr[:, j], ytr)
        pred_s = a * Xte[:, j] + b
        m_s = metrics(yte, pred_s)

        st.latex(rf"\text{{{target}}} = {a:.4f}\cdot \text{{{xname}}} {b:+.4f}")
        st.caption(
            f"Pente a = {a:.4f} : +1 unité de « {xname} » change la cible de {a:+.3f} en moyenne. "
            f"r = {corr[xname]:.3f}."
        )
        _reg_metrics_row(m_s)

        # Scatter of train/test points plus the fitted line
        xx = np.linspace(X[:, j].min(), X[:, j].max(), 100)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=Xtr[:, j],
                y=ytr,
                mode="markers",
                name="Apprentissage",
                marker=dict(color=PALETTE[0], opacity=0.4),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=Xte[:, j],
                y=yte,
                mode="markers",
                name="Test",
                marker=dict(color=PALETTE[2], opacity=0.85),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=xx,
                y=a * xx + b,
                mode="lines",
                name=f"y = {a:.2f}x {b:+.2f}",
                line=dict(color=PALETTE[1], width=3),
            )
        )
        fig.update_layout(xaxis_title=xname, yaxis_title=target)
        st.plotly_chart(style_fig(fig, 420), use_container_width=True, key="reg_line")

        section("Prédictions sur le test (10 premières)")
        prev = pd.DataFrame({xname: Xte[:, j], "Réel": yte, "Prédit": pred_s})
        prev["Erreur"] = prev["Réel"] - prev["Prédit"]
        st.dataframe(prev.head(10).round(2), use_container_width=True)

    # ---------- Multiple regression tab ----------
    with t_multi:
        st.markdown(
            "**Principe.** Toutes les variables ensemble : **Y = b₀ + b₁X₁ + … + bₙXₙ**. "
            "Les moindres carrés minimisent la somme des carrés des résidus. "
            "bⱼ = effet de +1 unité de Xⱼ, *les autres fixées*."
        )
        b0, coefs = multiple(Xtr, ytr)
        pred_m = b0 + Xte @ coefs
        m_m = metrics(yte, pred_m)

        terms = " ".join(f"{c:+.3f}·{f}" for f, c in zip(features, coefs))
        st.code(f"{target} = {b0:.3f} {terms}", language=None)
        _reg_metrics_row(m_m)

        # Refit on z-scored X so coefficients are comparable across variables
        Ztr, _ = normalize(Xtr, Xte)
        _, std_coefs = multiple(Ztr, ytr)
        table = pd.DataFrame(
            {"Coefficient": coefs, "Coef. standardisé": std_coefs, "r avec la cible": corr.values},
            index=features,
        )
        table = table.reindex(table["Coef. standardisé"].abs().sort_values(ascending=False).index)
        left, right = st.columns([1, 1.2])
        with left:
            st.caption(
                "Les coefficients bruts dépendent des unités ; les coefficients standardisés "
                "(effet de +1 écart-type) permettent de classer les variables."
            )
            st.dataframe(table.round(3), use_container_width=True)
        with right:
            s = table["Coef. standardisé"][::-1]
            fig = go.Figure(
                go.Bar(
                    x=s.values,
                    y=s.index,
                    orientation="h",
                    marker_color=[PALETTE[0] if v > 0 else PALETTE[1] for v in s.values],
                )
            )
            fig.update_layout(xaxis_title="Effet sur la cible pour +1 écart-type")
            st.plotly_chart(
                style_fig(fig, max(280, 28 * len(s))), use_container_width=True, key="reg_coefs"
            )
        # A coefficient whose sign differs from its correlation hints at multicollinearity
        flips = [
            f
            for f in features
            if np.sign(table.loc[f, "Coef. standardisé"]) != np.sign(corr[f]) and abs(corr[f]) > 0.1
        ]
        if flips:
            st.caption(
                f"Signe opposé à la corrélation simple pour : {', '.join(flips)} — "
                "signe de **multicolinéarité** (variables explicatives corrélées entre elles)."
            )

    # ---------- Evaluation and comparison tab ----------
    with t_cmp:
        section("Mesures de régression (cible continue)")
        reg = pd.DataFrame({f"Simple ({xname})": m_s, "Multiple": m_m}).T
        st.dataframe(reg.round(3), use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            _actual_vs_pred(yte, pred_s, "reg_avp_s", f"Simple ({xname})")
        with c2:
            _actual_vs_pred(yte, pred_m, "reg_avp_m", "Multiple")

        section("Accuracy, Precision, Recall, F1, matrice de confusion")
        # Turn the continuous target into 2 classes using the train median
        thr = float(np.median(ytr))
        st.markdown(
            f"Ces mesures sont des mesures de **classification** : on transforme la cible en deux classes "
            f"avec le seuil **médiane de l'apprentissage = {thr:.2f}** — « Élevé » si Y > seuil, sinon « Bas ». "
            "Le même seuil est appliqué aux valeurs réelles et aux prédictions."
        )
        y_cls = (yte > thr).astype(int)
        classes = ["Bas", "Élevé"]
        simple_classes = (pred_s > thr).astype(int)
        multiple_classes = (pred_m > thr).astype(int)
        res_s = assess(y_cls, simple_classes, 2)
        res_m = assess(y_cls, multiple_classes, 2)
        ts, tm = st.tabs([f"Simple ({xname})", "Multiple"])
        with ts:
            _results_block(res_s, classes, "reg_cls_s")
        with tm:
            _results_block(res_m, classes, "reg_cls_m")

        section("Synthèse")
        # Merge regression and classification scores into one table and chart
        cls = pd.DataFrame(
            {
                n: {k: r[k] for k in ("Accuracy", "Precision", "Recall", "F1-score")}
                for n, r in {f"Simple ({xname})": res_s, "Multiple": res_m}.items()
            }
        ).T
        summary = reg.join(cls)
        st.dataframe(summary.round(3), use_container_width=True)
        long = (
            summary[["R²", "Accuracy", "Precision", "Recall", "F1-score"]]
            .reset_index()
            .melt(id_vars="index", var_name="Mesure", value_name="Score")
        )
        fig = px.bar(
            long,
            x="Mesure",
            y="Score",
            color="index",
            barmode="group",
            color_discrete_sequence=PALETTE,
            labels={"index": "Modèle"},
        )
        fig.update_yaxes(range=[min(0, long["Score"].min()), 1.05])
        st.plotly_chart(style_fig(fig, 380), use_container_width=True, key="reg_cmp_bar")
