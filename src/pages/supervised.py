"""Tab "Apprentissage supervisé" — TP1 (k-NN), TP2 (Naive Bayes), TP3 (trees),
TP4 (linear regression, in regression.py).

The maths lives in src/algorithms/ (from scratch, numpy only). This file
only prepares the data, calls those functions and shows the results.
CART is scikit-learn's DecisionTreeClassifier, exactly as in TP3.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text

from ..algorithms.common import train_test_split, zscore, evaluate
from ..algorithms.knn import distances, knn_predict
from ..algorithms.naive_bayes import GaussianNB, MixedNB, MultinomialNB
from ..algorithms.decision_tree import C45
from ..core.styles import empty_state, section
from ..core.utils import MNIST_FULL_SAMPLE, PALETTE, SEQ_SCALE, SMS_FILE, style_fig
from ..core.utils import rust_backend as backend


# ---------- Settings ----------
MAX_ROWS = 5000  # above this, the tab works on a stratified sample


# ---------- Data preparation (shared by every algorithm) ----------
def _prepare(
    df: pd.DataFrame, target: str, features: list[str], test_ratio: float, seed: int
) -> dict:
    """Split, then fill missing values and encode, using the TRAINING part only."""
    # drop rows without a label, then map class names to indices 0 … K-1
    data = df.dropna(subset=[target]).reset_index(drop=True)
    classes = sorted(data[target].astype(str).unique(), key=lambda v: (len(v), v))
    y = data[target].astype(str).map({c: i for i, c in enumerate(classes)}).to_numpy()

    tr, te = train_test_split(len(data), test_ratio, seed)
    num = [
        f
        for f in features
        if pd.api.types.is_numeric_dtype(data[f])
        and not isinstance(data[f].dtype, pd.CategoricalDtype)
    ]
    cat = [f for f in features if f not in num]

    # numeric: fill with the training median; nominal: fill with the training mode
    Xn = data[num].astype(float).copy()
    Xn = Xn.fillna(Xn.iloc[tr].median()).fillna(0.0)
    Xc = data[cat].astype(str).replace("nan", np.nan).copy()
    for c in cat:
        mode = Xc[c].iloc[tr].mode()
        Xc[c] = Xc[c].fillna(mode.iloc[0] if len(mode) else "?")

    # nominal → integer codes (for Naive Bayes) and one-hot 0/1 (for k-NN and trees)
    codes = (
        np.column_stack([pd.Categorical(Xc[c]).codes for c in cat])
        if cat
        else np.zeros((len(data), 0), int)
    )
    n_values = [len(pd.Categorical(Xc[c]).categories) for c in cat]
    onehot = (
        pd.get_dummies(Xc, prefix_sep="=", dtype=float) if cat else pd.DataFrame(index=data.index)
    )
    X_all = pd.concat([Xn, onehot], axis=1)

    return dict(
        classes=classes,
        k=len(classes),
        y=y,
        tr=tr,
        te=te,
        X=X_all.to_numpy(float),
        names=list(X_all.columns),
        Xnum=Xn.to_numpy(float),
        Xcat=codes,
        n_values=n_values,
        num=num,
        cat=cat,
    )


# ---------- Display helpers ----------
def _metrics(res: dict) -> None:
    """Show the four macro-averaged scores side by side."""
    c = st.columns(4)
    c[0].metric("Accuracy", f"{res['Accuracy']:.3f}")
    c[1].metric("Precision", f"{res['Precision']:.3f}")
    c[2].metric("Recall", f"{res['Recall']:.3f}")
    c[3].metric("F1-score", f"{res['F1-score']:.3f}")


def _cm_fig(cm: np.ndarray, classes: list[str], height: int = 380) -> go.Figure:
    """Confusion matrix as a heatmap (rows = true class, columns = predicted)."""
    fig = px.imshow(
        cm,
        x=classes,
        y=classes,
        text_auto=True,
        color_continuous_scale=SEQ_SCALE,
        labels=dict(x="Prédit", y="Réel", color="Effectif"),
    )
    fig.update_xaxes(side="bottom", type="category")
    fig.update_yaxes(type="category")
    return style_fig(fig, height)


def _results_block(res: dict, classes: list[str], key: str) -> None:
    """Metrics, confusion matrix and per-class score table for one model."""
    _metrics(res)
    left, right = st.columns([1.1, 1])
    with left:
        st.plotly_chart(_cm_fig(res["cm"], classes), use_container_width=True, key=f"{key}_cm")
    with right:
        per = pd.DataFrame(res["per_class"], index=classes).round(3)
        per["Effectif test"] = res["cm"].sum(axis=1)
        st.caption("Scores par classe (la moyenne macro est affichée au-dessus).")
        st.dataframe(per, use_container_width=True)


# ---------- TP1 — k-NN ----------
@st.cache_data(show_spinner="Calcul des voisins en Rust…", max_entries=2)
def _rust_neighbors(Xtr, ytr, Xte, k, n_classes):
    return backend.knn_sweep(Xtr, ytr, Xte, k, n_classes)


def _tab_knn(P: dict, use_rust: bool) -> dict:
    """k-NN tab: run the chosen k, then plot the scores for k = 1 … 25."""
    st.markdown(
        "**Principe.** Pour chaque exemple de test : distance euclidienne à tous les exemples "
        "d'apprentissage, on garde les *k* plus proches, vote majoritaire. "
        "En cas d'égalité, la classe du plus proche voisin l'emporte."
    )
    c = st.columns([1, 1, 2])
    k = c[0].number_input("k (voisins)", 1, 50, 5, key="sup_knn_k")
    norm = c[1].checkbox(
        "Normalisation z-score",
        True,
        key="sup_knn_norm",
        help="Moyenne et écart-type calculés sur l'apprentissage seulement.",
    )

    Xtr, Xte = P["X"][P["tr"]], P["X"][P["te"]]
    if norm:
        Xtr, Xte = (backend.zscore if use_rust else zscore)(Xtr, Xte)
    ytr, yte = P["y"][P["tr"]], P["y"][P["te"]]
    assess = backend.evaluate if use_rust else evaluate
    k_max = min(25, len(ytr))
    if use_rust:
        predictions = _rust_neighbors(Xtr, ytr, Xte, max(25, int(k)), P["k"])
        pred = predictions[:, min(int(k), len(ytr)) - 1]
    else:
        D = distances(Xte, Xtr)
        pred = knn_predict(Xtr, ytr, Xte, int(k), P["k"], D=D)
    res = assess(yte, pred, P["k"])

    section(f"Résultats — k = {int(k)}")
    _results_block(res, P["classes"], "knn")

    # Reuse the computed neighbors for each k.
    section("Choix de k")
    rows = []
    for kk in range(1, k_max + 1):
        pred = predictions[:, kk - 1] if use_rust else knn_predict(Xtr, ytr, Xte, kk, P["k"], D=D)
        r = assess(yte, pred, P["k"])
        rows.append({"k": kk, **{m: r[m] for m in ("Accuracy", "Precision", "Recall", "F1-score")}})
    curve = pd.DataFrame(rows).set_index("k")
    best = int(curve["F1-score"].idxmax())
    fig = go.Figure()
    for i, m in enumerate(["F1-score", "Precision", "Recall", "Accuracy"]):
        fig.add_trace(
            go.Scatter(
                x=curve.index,
                y=curve[m],
                mode="lines+markers",
                name=m,
                line=dict(
                    color=PALETTE[i], width=2.5 if i == 0 else 1.5, dash=None if i == 0 else "dot"
                ),
            )
        )
    fig.add_vline(x=best, line_dash="dash", line_color=PALETTE[0])
    fig.update_layout(xaxis_title="k", yaxis_title="Score (moyenne macro)")
    fig.update_xaxes(dtick=1)
    st.plotly_chart(style_fig(fig, 380), use_container_width=True, key="knn_curve")
    st.caption(
        f"Meilleur k selon le F1-score : **k = {best}** (F1 = {curve.loc[best, 'F1-score']:.3f})."
    )
    return res


# ---------- TP2 — Naive Bayes ----------
def _tab_nb(P: dict, use_rust: bool) -> dict:
    """Naive Bayes tab: mixed Gaussian/categorical model, learned parameters, SMS demo."""
    st.markdown(
        "**Principe.** Bayes : P(c | x) ∝ P(c) · Π P(xⱼ | c), en supposant les variables indépendantes. "
        "Variables numériques → loi normale (moyenne, variance par classe). "
        "Variables nominales → fréquences avec lissage de Laplace (+1)."
    )
    tr, te = P["tr"], P["te"]
    model = (backend.MixedNB if use_rust else MixedNB)().fit(P["Xnum"][tr], P["Xcat"][tr], P["y"][tr], P["k"], P["n_values"])
    pred = model.predict(P["Xnum"][te], P["Xcat"][te])
    res = (backend.evaluate if use_rust else evaluate)(P["y"][te], pred, P["k"])

    kinds = []
    if P["num"]:
        kinds.append(f"{len(P['num'])} numériques (gaussienne)")
    if P["cat"]:
        kinds.append(f"{len(P['cat'])} nominales (catégorielle)")
    section("Résultats")
    st.caption("Variables utilisées : " + " · ".join(kinds))
    _results_block(res, P["classes"], "nb")

    with st.expander("Paramètres appris (ce que le modèle a « retenu »)"):
        st.markdown("**Probabilités a priori P(c)**")
        st.dataframe(
            pd.DataFrame({"P(c)": model.prior.round(4)}, index=P["classes"]).T,
            use_container_width=True,
        )
        if model.g is not None:
            show = P["num"][:12]
            st.markdown(
                "**Moyenne par classe** (variables numériques"
                + (", 12 premières" if len(P["num"]) > 12 else "")
                + ")"
            )
            st.dataframe(
                pd.DataFrame(model.g.mean[:, :12], index=P["classes"], columns=show).round(3),
                use_container_width=True,
            )
            st.markdown("**Variance par classe**")
            st.dataframe(
                pd.DataFrame(model.g.var[:, :12], index=P["classes"], columns=show).round(3),
                use_container_width=True,
            )

    _sms_demo(use_rust)
    return res


@st.cache_data(show_spinner="Naive Bayes sur les SMS…")
def _run_sms(seed: int, use_rust: bool) -> dict:
    """TP2 as in the notebook: bag-of-words, GaussianNB vs MultinomialNB."""
    from sklearn.feature_extraction.text import CountVectorizer

    sms = pd.read_csv(SMS_FILE, sep="\t", header=None, names=["label", "message"], quoting=3)
    y = (sms["label"] == "spam").astype(int).to_numpy()
    tr, te = train_test_split(len(sms), 0.2, seed)
    vec = CountVectorizer()  # vocabulary from training only
    X_tr, X_te = vec.fit_transform(sms["message"].iloc[tr]), vec.transform(sms["message"].iloc[te])

    out = {"n": len(sms), "vocab": X_tr.shape[1]}
    assess = backend.evaluate if use_rust else evaluate
    g = (backend.GaussianNB if use_rust else GaussianNB)().fit(X_tr.toarray().astype(np.float32), y[tr], 2)
    out["GaussianNB"] = assess(y[te], g.predict(X_te.toarray().astype(np.float32)), 2)
    m = (backend.MultinomialNB if use_rust else MultinomialNB)().fit(X_tr, y[tr], 2)
    out["MultinomialNB"] = assess(y[te], m.predict(X_te), 2)
    return out


def _sms_demo(use_rust: bool) -> None:
    """Optional SMS spam comparison, run only when the button is clicked."""
    if not SMS_FILE.exists():
        return
    section("TP2 — SMS Spam : GaussianNB vs MultinomialNB")
    st.markdown(
        "Chaque SMS devient un vecteur de **nombres de mots** (sac de mots). "
        "MultinomialNB modélise directement ces comptages ; GaussianNB suppose une loi normale, "
        "mal adaptée à des comptages presque toujours nuls."
    )
    if not st.button("Lancer la comparaison sur les SMS", key="sup_sms_btn"):
        return
    out = _run_sms(43, use_rust)
    st.caption(f"{out['n']} SMS · vocabulaire de {out['vocab']} mots · spam = classe positive.")
    table = pd.DataFrame(
        {
            name: {m: out[name][m] for m in ("Accuracy", "Precision", "Recall", "F1-score")}
            for name in ("GaussianNB", "MultinomialNB")
        }
    ).T.round(4)
    st.dataframe(table, use_container_width=True)
    c = st.columns(2)
    for col, name in zip(c, ("GaussianNB", "MultinomialNB")):
        with col:
            st.markdown(f"**{name}**")
            st.plotly_chart(
                _cm_fig(out[name]["cm"], ["ham", "spam"], 320),
                use_container_width=True,
                key=f"sms_{name}",
            )


# ---------- TP3 — Decision trees ----------
@st.cache_data(show_spinner="Construction de l'arbre C4.5…")
def _fit_c45(X_tr, y_tr, k, min_leaf, max_depth, prune, use_rust):
    """Train the hand-written C4.5 tree (cached, it can be slow)."""
    model = backend.C45 if use_rust else C45
    return model(k, min_leaf=min_leaf, max_depth=max_depth, prune=prune).fit(X_tr, y_tr)


@st.cache_resource(show_spinner="CART + élagage (validation croisée)…", max_entries=8)
def _fit_cart(X_tr, y_tr, prune: bool, seed: int):
    """Train CART, then pick the pruning strength α by cross-validation."""
    full = DecisionTreeClassifier(criterion="gini", random_state=seed).fit(X_tr, y_tr)
    if not prune or len(y_tr) < 10:
        return full, full, None
    # candidate α values come from sklearn's pruning path (last one = root only)
    alphas = full.cost_complexity_pruning_path(X_tr, y_tr).ccp_alphas[:-1]
    if len(alphas) == 0:
        return full, full, None
    if len(alphas) > 20:  # keep the search quick
        alphas = alphas[np.linspace(0, len(alphas) - 1, 20).astype(int)]
    # fewer folds when the smallest class is tiny
    cv = min(5, int(np.bincount(y_tr).min())) if np.bincount(y_tr).min() >= 2 else 2
    scores = [
        cross_val_score(
            DecisionTreeClassifier(criterion="gini", ccp_alpha=a, random_state=seed),
            X_tr,
            y_tr,
            cv=cv,
            n_jobs=-1,
        ).mean()
        for a in alphas
    ]
    best = float(alphas[int(np.argmax(scores))])
    pruned = DecisionTreeClassifier(criterion="gini", ccp_alpha=best, random_state=seed).fit(
        X_tr, y_tr
    )
    return full, pruned, (alphas, scores, best)


def _tab_trees(P: dict, seed: int, use_rust: bool) -> tuple[dict, dict]:
    """Decision tree tab: C4.5 and CART trained and shown side by side."""
    st.markdown(
        "**C4.5** (codé à la main) : coupure choisie par le **gain ratio** "
        "= gain d'information / split info, élagage par **erreur pessimiste** (CF = 25 %). "
        "**CART** (scikit-learn) : coupure par l'**indice de Gini**, élagage **coût-complexité** "
        "(α choisi par validation croisée)."
    )
    c = st.columns(3)
    prune = c[0].checkbox("Élagage", True, key="sup_tree_prune")
    min_leaf = c[1].number_input("Exemples min. par branche", 1, 50, 2, key="sup_tree_minleaf")
    max_depth = c[2].number_input("Profondeur max.", 1, 30, 12, key="sup_tree_depth")

    Xtr, Xte = P["X"][P["tr"]], P["X"][P["te"]]
    ytr, yte = P["y"][P["tr"]], P["y"][P["te"]]

    c45 = _fit_c45(Xtr, ytr, P["k"], int(min_leaf), int(max_depth), prune, use_rust)
    res_c45 = (backend.evaluate if use_rust else evaluate)(yte, c45.predict(Xte), P["k"])
    full, cart, path = _fit_cart(Xtr, ytr, prune, seed)
    res_cart = evaluate(yte, cart.predict(Xte), P["k"])

    t1, t2 = st.tabs(["C4.5", "CART"])
    with t1:
        n_after = C45.count_leaves(c45.root)
        st.caption(
            f"Feuilles : {c45.leaves_before} avant élagage → {n_after} après."
            if prune
            else f"Feuilles : {n_after} (sans élagage)."
        )
        _results_block(res_c45, P["classes"], "c45")
        section("Arbre C4.5")
        st.code(c45.to_text(P["names"], P["classes"]), language=None)
    with t2:
        st.caption(
            f"Feuilles : {full.get_n_leaves()} avant élagage → {cart.get_n_leaves()} après."
            + (f" α = {path[2]:.4f}" if path else "")
        )
        _results_block(res_cart, P["classes"], "cart")
        if path:
            alphas, scores, best = path
            fig = go.Figure(
                go.Scatter(x=alphas, y=scores, mode="lines+markers", line=dict(color=PALETTE[0]))
            )
            fig.add_vline(x=best, line_dash="dash", line_color=PALETTE[1])
            fig.update_layout(xaxis_title="ccp_alpha", yaxis_title="Accuracy (validation croisée)")
            st.plotly_chart(style_fig(fig, 300), use_container_width=True, key="cart_alpha")
        section("Arbre CART")
        st.code(
            export_text(cart, feature_names=P["names"], class_names=P["classes"], decimals=3),
            language=None,
        )
    return res_c45, res_cart


# ---------- Public renderer ----------
def render(*, use_rust: bool = False) -> None:
    """Draw the supervised-learning tab."""
    df: pd.DataFrame | None = st.session_state.df
    if df is None:
        empty_state(
            "Aucun jeu de données",
            "Chargez un jeu dans l'onglet Prétraitement (les jeux « TP · … » viennent des TP 1 à 3).",
        )
        return

    mode = st.radio(
        "Type de problème",
        ["Classification · TP 1-3", "Régression linéaire · TP 4"],
        horizontal=True,
        key="sup_mode",
    )
    if mode.startswith("Régression"):
        from . import regression

        regression.render(df, use_rust=use_rust)
        return

    # pick the target, the features and the train/test split
    section("Configuration")
    cols = list(df.columns)
    c = st.columns([1, 2, 1, 1])
    target = c[0].selectbox("Classe à prédire", cols, index=len(cols) - 1, key="sup_target")
    pool = [x for x in cols if x != target]
    features = c[1].multiselect("Variables", pool, default=pool, key="sup_features")
    test_ratio = c[2].slider("Part de test", 0.1, 0.5, 0.2, 0.05, key="sup_test")
    seed = int(c[3].number_input("Graine (seed)", 0, 10_000, 43, key="sup_seed"))

    # sanity checks on the chosen target
    if not features:
        st.info("Choisissez au moins une variable.")
        return
    n_classes = df[target].nunique()
    if n_classes < 2:
        st.error("La classe à prédire n'a qu'une seule valeur.")
        return
    if n_classes > 30:
        st.error(
            f"« {target} » a {n_classes} valeurs différentes : ce n'est pas une classe. "
            "Choisissez une colonne nominale."
        )
        return

    # Keep full-data runs explicit because exact k-NN still compares every pair.
    full_data = False
    if use_rust and len(df) > MAX_ROWS:
        full_data = st.checkbox(
            f"Utiliser les {len(df):,} lignes".replace(",", " "),
            value=st.session_state.source_name == MNIST_FULL_SAMPLE,
            help="Le k-NN exact peut prendre du temps sur un jeu volumineux.",
            key="sup_rust_full",
        )
    if len(df) > MAX_ROWS and not full_data:
        n_rows = st.slider(
            f"Taille de l'échantillon (le jeu a {len(df):,} lignes)".replace(",", " "),
            500,
            min(len(df), 10_000),
            MAX_ROWS,
            500,
            key="sup_rows",
            help="Échantillon stratifié sur la classe. Plus grand = plus lent (surtout C4.5).",
        )
        if n_rows < len(df):
            frac = n_rows / len(df)
            df = (
                df.groupby(df[target].astype(str), group_keys=False, observed=True)
                .apply(lambda g: g.sample(max(1, round(len(g) * frac)), random_state=seed))
                .reset_index(drop=True)
            )

    P = _prepare(df, target, features, test_ratio, seed)
    if not len(P["tr"]) or not len(P["te"]):
        st.info("Il faut au moins une ligne d’apprentissage et une ligne de test.")
        return
    st.caption(
        f"{len(P['tr'])} exemples d'apprentissage · {len(P['te'])} de test · "
        f"{P['k']} classes : {', '.join(P['classes'][:10])}{' …' if P['k'] > 10 else ''}"
    )

    tab_knn, tab_nb, tab_tree, tab_cmp = st.tabs(
        ["k-NN · TP1", "Naive Bayes · TP2", "Arbres de décision · TP3", "Comparaison"]
    )
    with tab_knn:
        r_knn = _tab_knn(P, use_rust)
    with tab_nb:
        r_nb = _tab_nb(P, use_rust)
    with tab_tree:
        r_c45, r_cart = _tab_trees(P, seed, use_rust)
    with tab_cmp:
        section("Les quatre modèles sur le même découpage")
        allres = {"k-NN": r_knn, "Naive Bayes": r_nb, "C4.5": r_c45, "CART": r_cart}
        table = pd.DataFrame(
            {
                n: {m: r[m] for m in ("Accuracy", "Precision", "Recall", "F1-score")}
                for n, r in allres.items()
            }
        ).T
        st.dataframe(table.round(4), use_container_width=True)
        long = table.reset_index().melt(id_vars="index", var_name="Mesure", value_name="Score")
        fig = px.bar(
            long,
            x="Mesure",
            y="Score",
            color="index",
            barmode="group",
            color_discrete_sequence=PALETTE,
            labels={"index": "Modèle"},
        )
        fig.update_yaxes(range=[0, 1.05])
        st.plotly_chart(style_fig(fig, 400), use_container_width=True, key="cmp_bar")
