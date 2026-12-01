"""Tab "Apprentissage supervisé" — TP1 (k-NN), TP2 (Naive Bayes), TP3 (trees),
TP4 (linear regression, in regression.py).

The maths lives in src/algorithms/ (from scratch, numpy only). This file
only prepares the data, calls those functions and shows the results.
CART is scikit-learn's DecisionTreeClassifier, exactly as in TP3.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text

from ..algorithms.common import evaluate, train_test_split
from ..algorithms.knn import knn_sweep
from ..algorithms.naive_bayes import GaussianNB, MixedNB, MultinomialNB
from ..algorithms.decision_tree import C45
from ..core.styles import empty_state, section
from ..core.utils import PALETTE, SEQ_SCALE, SMS_FILE, style_fig
from ..core.utils import rust_backend as backend


# ---------- Settings ----------
DEFAULT_ROWS = 5_000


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
    training_medians = Xn.iloc[tr].median()
    Xn = Xn.fillna(training_medians)
    Xn = Xn.fillna(0.0)
    Xc = data[cat].astype(str).replace("nan", np.nan).copy()
    for c in cat:
        mode = Xc[c].iloc[tr].mode()
        Xc[c] = Xc[c].fillna(mode.iloc[0] if len(mode) else "?")

    # nominal → integer codes (for Naive Bayes) and one-hot 0/1 (for k-NN and trees)
    if cat:
        categories = [pd.Categorical(Xc[c]) for c in cat]
        codes = np.column_stack([column.codes for column in categories])
        n_values = [len(column.categories) for column in categories]
        onehot = pd.get_dummies(Xc, prefix_sep="=", dtype=float)
    else:
        codes = np.zeros((len(data), 0), int)
        n_values = []
        onehot = pd.DataFrame(index=data.index)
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
    controls, _ = st.columns([1, 3])
    k = controls.number_input("k (voisins)", 1, 50, 5, key="sup_knn_k")

    Xtr, Xte = P["X"][P["tr"]], P["X"][P["te"]]
    ytr, yte = P["y"][P["tr"]], P["y"][P["te"]]
    assess = backend.evaluate if use_rust else evaluate
    k_max = min(25, len(ytr))
    selected_k = min(int(k), len(ytr))
    sweep_max = max(k_max, selected_k)
    if use_rust:
        predictions = _rust_neighbors(Xtr, ytr, Xte, sweep_max, P["k"])
    else:
        predictions = knn_sweep(Xtr, ytr, Xte, sweep_max, P["k"])
    pred = predictions[:, selected_k - 1]
    res = assess(yte, pred, P["k"])

    section(f"Résultats — k = {int(k)}")
    _results_block(res, P["classes"], "knn")

    # Reuse the computed neighbors for each k.
    section("Choix de k")
    rows = []
    for neighbors in range(1, k_max + 1):
        pred = predictions[:, neighbors - 1]
        scores = assess(yte, pred, P["k"])
        rows.append(
            {
                "k": neighbors,
                "Accuracy": scores["Accuracy"],
                "Precision": scores["Precision"],
                "Recall": scores["Recall"],
                "F1-score": scores["F1-score"],
            }
        )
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
    model_class = backend.MixedNB if use_rust else MixedNB
    assess = backend.evaluate if use_rust else evaluate
    model = model_class()
    model.fit(
        P["Xnum"][tr],
        P["Xcat"][tr],
        P["y"][tr],
        P["k"],
        P["n_values"],
    )
    predictions = model.predict(P["Xnum"][te], P["Xcat"][te])
    res = assess(P["y"][te], predictions, P["k"])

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


def _pruning_summary(before: int, after: int, prune: bool, alpha=None) -> None:
    if not prune:
        st.caption(f"Sans élagage · {after} feuilles")
        return

    columns = st.columns(4 if alpha is not None else 3)
    columns[0].metric("Feuilles avant", before)
    columns[1].metric("Feuilles après", after)
    columns[2].metric("Feuilles en moins", before - after)
    if alpha is not None:
        columns[3].metric("α retenu", f"{alpha:.4g}", help="Force d’élagage choisie par validation croisée.")


def _tree_view(root, read_node, key: str) -> None:
    """Show a short decision diagram rooted at the branch selected in the UI."""
    nodes = {}
    pending = [(root, "")]
    while pending:
        node, path = pending.pop()
        label, samples, children = read_node(node)
        nodes[path] = label, samples, bool(children)
        if children:
            left, right = children
            pending.append((right, path + "D"))
            pending.append((left, path + "G"))

    branches = [path for path, (_, _, is_split) in nodes.items() if is_split]
    focus = ""
    if len(branches) > 1:
        focus = st.selectbox(
            "Branche à explorer",
            branches,
            format_func=lambda path: "Racine" if not path else f"{path} · {nodes[path][0]}",
            key=f"{key}_branch",
        )

    dot = [
        "digraph Tree {",
        'graph [bgcolor="transparent", ordering=out, splines=spline, ranksep=0.6, nodesep=0.25, pad=0.12]',
        'node [shape=box, style=filled, fontname="sans-serif", fontsize=13,'
        ' fontcolor="#FAFAFA", margin="0.18,0.10"]',
        'edge [color="#737373", fontcolor="#D4D4D4", fontname="sans-serif", fontsize=12]',
    ]
    hidden_branches = False
    for path, (label, samples, is_split) in nodes.items():
        if not path.startswith(focus):
            continue
        depth = len(path) - len(focus)
        if depth > 2:
            continue

        node_id = f"n{path}"
        short_label = label if len(label) <= 36 else f"{label[:33]}…"
        caption = f"{short_label}\n{samples} ex. d’apprentissage"
        if is_split and depth == 2:
            hidden_branches = True
            fill, border = "#242424", "#737373"
            caption += "\nSuite de la branche ↓"
        elif is_split:
            fill, border = "#142644", "#3B82F6"
        else:
            fill, border = "#103329", "#10B981"
        dot.append(
            f'{node_id} [label={json.dumps(caption, ensure_ascii=False)}, '
            f'tooltip={json.dumps(label, ensure_ascii=False)}, fillcolor="{fill}", color="{border}"]'
        )
        if depth > 0:
            answer = "Oui" if path.endswith("G") else "Non"
            dot.append(f'n{path[:-1]} -> {node_id} [label="{answer}"]')

    dot.append("}")
    if hidden_branches:
        st.caption("G = Oui (gauche) · D = Non (droite). Sélectionnez une branche pour voir la suite.")
    st.graphviz_chart("\n".join(dot), use_container_width=True)


def _tab_trees(P: dict, seed: int, use_rust: bool) -> tuple[dict, dict]:
    """Decision tree tab: C4.5 and CART trained and shown side by side."""
    st.markdown(
        "**C4.5** (codé à la main) : coupure choisie par le **gain ratio** "
        "= gain d'information / split info, élagage par **erreur pessimiste** (CF = 25 %). "
        "**CART** (scikit-learn) : coupure par l'**indice de Gini**, élagage **coût-complexité** "
        "(α choisi par validation croisée)."
    )
    prune = st.checkbox("Élagage", True, key="sup_tree_prune")

    Xtr, Xte = P["X"][P["tr"]], P["X"][P["te"]]
    ytr, yte = P["y"][P["tr"]], P["y"][P["te"]]

    t1, t2 = st.tabs(["C4.5", "CART"])
    with t1:
        leaf_control, depth_control = st.columns(2)
        min_leaf = leaf_control.number_input(
            "Exemples min. dans chaque nœud enfant",
            1,
            50,
            2,
            key="sup_tree_minleaf",
            help="Une coupure crée deux nœuds enfants. Chacun doit contenir au moins ce nombre d’exemples.",
        )
        max_depth = depth_control.number_input("Profondeur max.", 1, 30, 12, key="sup_tree_depth")
        c45 = _fit_c45(Xtr, ytr, P["k"], int(min_leaf), int(max_depth), prune, use_rust)
        assess = backend.evaluate if use_rust else evaluate
        c45_predictions = c45.predict(Xte)
        res_c45 = assess(yte, c45_predictions, P["k"])
        _pruning_summary(c45.leaves_before, C45.count_leaves(c45.root), prune)

        def read_c45_node(node):
            if "feature" not in node:
                return f"Classe : {P['classes'][node['class']]}", node["n"], ()
            feature = P["names"][node["feature"]]
            return f"{feature} ≤ {node['threshold']:.4g} ?", node["n"], (node["left"], node["right"])

        section("Arbre C4.5")
        _tree_view(c45.root, read_c45_node, "c45")
        with st.expander("Règles complètes en texte"):
            st.code(c45.to_text(P["names"], P["classes"]), language=None)
        section("Résultats sur le test")
        _results_block(res_c45, P["classes"], "c45")
    with t2:
        full, cart, path = _fit_cart(Xtr, ytr, prune, seed)
        cart_predictions = cart.predict(Xte)
        res_cart = evaluate(yte, cart_predictions, P["k"])
        alpha = path[2] if path else None
        _pruning_summary(full.get_n_leaves(), cart.get_n_leaves(), prune, alpha)
        tree = cart.tree_

        def read_cart_node(node):
            samples = tree.n_node_samples[node]
            left, right = tree.children_left[node], tree.children_right[node]
            if left == right:
                class_index = cart.classes_[np.argmax(tree.value[node, 0])]
                return f"Classe : {P['classes'][class_index]}", samples, ()
            feature = P["names"][tree.feature[node]]
            return f"{feature} ≤ {tree.threshold[node]:.4g} ?", samples, (left, right)

        section("Arbre CART")
        _tree_view(0, read_cart_node, "cart")
        with st.expander("Règles en texte"):
            st.code(
                export_text(cart, feature_names=P["names"], class_names=P["classes"], decimals=3),
                language=None,
            )
        section("Résultats sur le test")
        _results_block(res_cart, P["classes"], "cart")
        if path:
            alphas, scores, best = path
            fig = go.Figure(
                go.Scatter(x=alphas, y=scores, mode="lines+markers", line=dict(color=PALETTE[0]))
            )
            fig.add_vline(x=best, line_dash="dash", line_color=PALETTE[1])
            fig.update_layout(xaxis_title="ccp_alpha", yaxis_title="Accuracy (validation croisée)")
            with st.expander("Choix du paramètre d’élagage α"):
                st.plotly_chart(style_fig(fig, 300), use_container_width=True, key="cart_alpha")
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

    total_rows = len(df)
    if total_rows > DEFAULT_ROWS:
        row_options = list(range(500, DEFAULT_ROWS + 1, 500))
        row_options.extend(range(2 * DEFAULT_ROWS, total_rows, DEFAULT_ROWS))
        row_options.append(total_rows)
        n_rows = st.select_slider(
            "Taille de l'échantillon",
            options=row_options,
            value=DEFAULT_ROWS,
            format_func=lambda count: (
                f"Toutes les lignes ({count:,})" if count == total_rows else f"{count:,}"
            ).replace(",", " "),
            key="sup_rows",
            help="Échantillon stratifié sur la classe. Le k-NN exact et C4.5 peuvent prendre du temps.",
        )
        if n_rows < total_rows:
            groups = list(df.groupby(df[target].astype(str), observed=True))
            # Reserve one row per group, then distribute the remaining quota proportionally.
            remaining_sample = n_rows - len(groups)
            remaining_rows = total_rows - len(groups)
            sampled_groups = []
            cumulative_rows = 0
            allocated_rows = 0
            for _, group in groups:
                cumulative_rows += len(group) - 1
                cumulative_quota = cumulative_rows * remaining_sample // remaining_rows
                group_size = 1 + cumulative_quota - allocated_rows
                # -------------------------------------------------- 
                sampled_groups.append(group.sample(n=group_size, random_state=seed))
                # --------------------------------------------------

                allocated_rows = cumulative_quota
            df = pd.concat(sampled_groups, ignore_index=True)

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
