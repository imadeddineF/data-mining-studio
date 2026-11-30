# Data Mining Studio

Interactive data-mining pipeline built with Streamlit — Mini-projet *Fouille de Données 1*, Faculté d'Informatique 2025-2026.

The app covers the full pipeline in three coordinated tabs:

| Volet | Contenu |
|------|--------|
| **Prétraitement** | Import (CSV / TSV / Excel / JSON / Parquet / **ARFF Weka**) · exploration (stats, types, missing) · nettoyage (drop / impute) · normalisation (Min-Max, Z-score) · visualisation (boxplot, scatter, histogram, heatmap) |
| **Clustering** | K-Means & K-Medoids **implémentés from scratch** · courbe d'Elbow · score de Silhouette · projection 2D (PCA) |
| **Classification** | Train/test split · **k-NN** (k=1..30) · **Naïve Bayes gaussien** · **Arbres de décision** (CART / Gini, C4.5-like / entropie) · + bonus (Random Forest, Gradient Boosting, Régression logistique, SVM) · encodage automatique des attributs nominaux · matrice de confusion · Accuracy / Precision / Recall / F1 · importance des variables |

Les benchmarks des TP1–TP3 sont livrés au format Weka ARFF dans `data/arff/`
(`contact-lenses`, `diabetes`, `hepatitisequilibre`, `lymph`, `hypothyroid`) et
accessibles en un clic depuis le menu d'échantillons du volet Prétraitement.

## Quick start

```bash
make install   # create venv & install dependencies
make run       # launch Streamlit on http://localhost:8501
```

Other targets:

```bash
make help      # list every target
make dev       # run with auto-reload
make lint      # syntax check
make clean     # remove caches
```

## Project layout

```
mini-projet/
├── app.py                # Streamlit entry point
├── Makefile              # install / run / dev / lint / clean
├── requirements.txt
├── .streamlit/config.toml
└── src/
    ├── styles.py         # custom CSS + UI primitives
    ├── utils.py          # data loading, plot theming, session state
    ├── preprocessing.py  # Volet 1
    ├── clustering.py     # Volet 2 (K-Means & K-Medoids from scratch)
    └── classification.py # Volet 3
```

## Stack

Streamlit · scikit-learn · Plotly · pandas · numpy
