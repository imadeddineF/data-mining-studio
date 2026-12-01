# 00 — The big picture (read this first)

This file explains **what each part does in general**, with no code.
The other files go through the code line by line:

| File | Content | Code |
|---|---|---|
| [01-pretraitement.md](01-pretraitement.md) | Loading, exploring, cleaning, normalizing, plotting | `src/pages/preprocessing.py`, `src/core/utils.py` |
| [02-preparation-supervise.md](02-preparation-supervise.md) | What happens to the data **before** any model: split, missing values, encoding, evaluation | `src/pages/supervised.py` (`_prepare`, `render`), `src/algorithms/` (shared helpers) |
| [03-knn.md](03-knn.md) | TP1 — k nearest neighbours | `src/algorithms/knn.py` + `_tab_knn` |
| [04-naive-bayes.md](04-naive-bayes.md) | TP2 — Naive Bayes (Gaussian, categorical, multinomial) | `src/algorithms/naive_bayes.py` + `_tab_nb` |
| [05-arbres-de-decision.md](05-arbres-de-decision.md) | TP3 — C4.5 (by hand) and CART (scikit-learn) | `src/algorithms/decision_tree.py` + `_tab_trees` |
| [06-regression-lineaire.md](06-regression-lineaire.md) | TP4 — simple and multiple linear regression | `src/algorithms/linear_regression.py` + `src/pages/regression.py` |

---

## 1. How the app is organized

```
app.py                 → creates the page and the 4 main tabs
src/pages/preprocessing.py   → tab "Prétraitement"
src/pages/supervised.py      → tab "Supervisé · TP 1–4" (classification)
src/pages/regression.py      → regression mode of that same tab (TP4)
src/algorithms/   → THE MATHS: every algorithm coded by hand with numpy
src/core/utils.py           → file reading (CSV, ARFF…), shared state, chart style
```

**Key idea to say to the teacher:** the user interface (Streamlit) and the
algorithms are **separated**. The `src/algorithms/` folder contains only numpy maths, no
display; it can be read and tested on its own. The other files just prepare the
data, call those functions and display the results.

**Streamlit in one sentence:** every time the user clicks something, the
whole Python script runs again from top to bottom. That's why the app stores
the data in `st.session_state` (a dictionary that survives between runs).

Two copies of the data are stored:
- `raw_df` = the file as it was loaded (never modified),
- `df` = the working copy, which cleaning/normalization modify.
  "Réinitialiser" copies `raw_df` back into `df`.

---

## 2. Preprocessing (in general)

Goal: get **clean, usable** data before learning anything.

1. **Import**: read the file (CSV, Excel, JSON, Parquet, **ARFF** from Weka).
   In ARFF, the header says which columns are numeric and which are nominal
   (`{a,b,c}`); `?` means a missing value.
2. **Explore**: number of rows/columns, descriptive statistics (mean, std,
   min, max, quartiles), the type of each column, missing values per column.
3. **Clean** (missing values), several strategies:
   - delete rows, or delete columns, that contain missing values;
   - **impute** = replace the missing value with the mean, the median
     (numeric columns), the mode (most frequent value, works for all types)
     or a fixed value.
4. **Normalize**: put the numeric columns on the same scale:
   - **Min-Max**: `x' = (x − min) / (max − min)` → between 0 and 1;
   - **Z-score**: `x' = (x − mean) / std` → mean 0, standard deviation 1.
   Why? Distance-based algorithms (k-NN, K-Means) would otherwise be
   dominated by the column with the biggest numbers.
5. **Visualize**: boxplot (spread and outliers), scatter (relationship
   between 2 variables), histogram (distribution), correlation heatmap.

---

## 3. Supervised learning (in general)

**Supervised** = we have examples whose answer is known (the *class* or
*target*). The model learns from them and then predicts the answer for new examples.

- **Classification**: the answer is a category (spam/ham, digit 0–9…) → TP1–3.
- **Regression**: the answer is a continuous number (disease progression) → TP4.

**The protocol is always the same:**
1. Split the data into **training** (80 %) and **test** (20 %), at random.
2. Learn **only** on the training part.
3. Predict on the test part, which the model has never seen.
4. Compare predictions with the true answers → metrics.

### k-NN (TP1)
No real "training": the model memorizes the examples. To classify a new
point, it computes its **distance** to all training points, keeps the
**k closest**, and takes a **majority vote** of their classes.
Sensitive to scale → normalize first.

### Naive Bayes (TP2)
Probabilistic. Bayes' theorem: `P(class | x) ∝ P(class) × P(x | class)`.
"Naive" = the variables are assumed **independent** given the class, so
`P(x | class)` = product of `P(xⱼ | class)` for each variable.
- numeric variable → normal (Gaussian) law with the class's mean/variance;
- nominal variable → frequency counts, with **Laplace smoothing** (+1);
- word counts (SMS) → multinomial model.
The predicted class is the one with the highest probability.

### Decision trees (TP3)
A sequence of questions (`bmi <= 26.5 ?`). At each node we choose the question
that best separates the classes:
- **C4.5** (coded by hand): **gain ratio** = information gain / split info;
  pruning by **pessimistic error**.
- **CART** (scikit-learn): **Gini index**; pruning by **cost-complexity**
  with α chosen by cross-validation.
Pruning = cutting branches that only learn the noise (overfitting).

### Linear regression (TP4)
- **Simple**: `Y = aX + b`, one variable. `a = cov(X,Y)/var(X)`, `b = Ȳ − aX̄`.
- **Multiple**: `Y = b₀ + b₁X₁ + … + bₙXₙ`, `β = (XᵀX)⁻¹Xᵀy`.
Both minimize the sum of squared errors (**least squares**).

### Evaluation metrics
Confusion matrix: row = true class, column = predicted class.
For a class c: **TP** = correctly predicted c, **FP** = predicted c but wrong,
**FN** = really c but missed.
- **Accuracy** = correct predictions / total
- **Precision** = TP / (TP + FP) → "when I say c, am I right?"
- **Recall** = TP / (TP + FN) → "of all the c's, how many did I find?"
- **F1** = 2·P·R / (P + R) → harmonic mean of the two
With more than 2 classes, we compute them per class then take the
**macro average** (simple average over the classes).

Regression: **MAE** (mean absolute error), **MSE** (mean squared error),
**RMSE** (√MSE, same unit as Y), **R²** (share of the variance explained;
1 = perfect, 0 = no better than predicting the mean).
