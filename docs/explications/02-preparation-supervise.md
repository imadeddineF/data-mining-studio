# 02 — Supervised tab: preparing the data and evaluating

Before k-NN, Naive Bayes or the trees, **the same preparation** is done
once and shared by all models, so that they are compared fairly on the
**same split**.

Files: [src/pages/supervised.py](../../src/pages/supervised.py) (`render`, `_prepare`)
and [src/algorithms/common.py](../../src/algorithms/common.py) (shared helpers, lines 23–67).

---

## Part A — `render()`: the configuration (supervised.py, lines 291–362)

```python
df = st.session_state.df                 # the data AFTER preprocessing
if df is None: empty_state(...); return  # nothing loaded → message
```
The supervised tab works on the cleaned/normalized `df` from tab 1.

```python
mode = st.radio("Type de problème", ["Classification · TP 1–3", "Régression linéaire · TP 4"])
if mode.startswith("Régression"):
    regression.render(df); return        # TP4 → see file 06
```

```python
target   = selectbox("Classe à prédire", cols, index=len(cols) - 1)  # last column by default
features = multiselect("Variables", pool, default=pool)              # all others
test_ratio = slider("Part de test", 0.1, 0.5, 0.2)                   # 20 % test by default
seed = number_input("Graine (seed)", ..., 43)
```
- In ARFF/CSV files the class is usually the **last column** → default.
- The **seed** fixes the random draw: same seed = same split = reproducible results.

**Cases checked (lines 315–325):**
| Case | Reaction |
|---|---|
| No variable selected | message, stop |
| Class with a single value | error: nothing to learn |
| Class with > 30 different values | error: it's probably a numeric column (e.g. age), not a class |

**Big dataset (lines 329–338):** above 5000 rows (e.g. MNIST 70 000 × 784)
k-NN would need several GB of memory and C4.5 several minutes. So we take
a **stratified sample**:
```python
frac = n_rows / len(df)
df = df.groupby(df[target].astype(str)).apply(lambda g: g.sample(round(len(g) * frac), random_state=seed))
```
`groupby(target)` → for **each class** we take the same fraction → the class
proportions stay the same as in the full dataset (= stratified).

Then: `P = _prepare(...)`, and the 4 tabs (k-NN, NB, trees, comparison) all
receive the same `P`.

---

## Part B — `_prepare()`: line by line (supervised.py, lines 31–59)

```python
data = df.dropna(subset=[target]).reset_index(drop=True)
```
**Case:** a row whose **class** is missing can't be used to learn or to
evaluate → removed. (Missing values in the *variables* are handled below.)

```python
classes = sorted(data[target].astype(str).unique(), key=lambda v: (len(v), v))
y = data[target].astype(str).map({c: i for i, c in enumerate(classes)}).to_numpy()
```
- Algorithms work with numbers: each class name becomes an index 0…K−1.
  Example: `["ham", "spam"]` → ham = 0, spam = 1.
- Sorting by (length, text): so "2" comes before "10" (natural order for digits).

```python
tr, te = A.train_test_split(len(data), test_ratio, seed)
```
→ see Part C. `tr` and `te` are lists of **row numbers**.

```python
num = [f for f in features if is_numeric_dtype(data[f]) and not Categorical]
cat = [f for f in features if f not in num]
```
Split the variables into **numeric** and **nominal** (categorical / text).
They are not treated the same way.

### Missing values — using the training set ONLY
```python
Xn = data[num].astype(float).copy()
Xn = Xn.fillna(Xn.iloc[tr].median()).fillna(0.0)
```
- Numeric: a NaN is replaced by the **median computed on the training rows**
  (`iloc[tr]`). Why not the median of all data? Because the test set must
  simulate **unknown** data: using it to compute the median would leak
  information (**data leakage**).
- `.fillna(0.0)`: special case where a column is **entirely empty** in
  the training set → median = NaN → we put 0.

```python
Xc = data[cat].astype(str).replace("nan", np.nan).copy()
for c in cat:
    mode = Xc[c].iloc[tr].mode()
    Xc[c] = Xc[c].fillna(mode.iloc[0] if len(mode) else "?")
```
- Nominal: converted to text; `astype(str)` turns NaN into the text "nan",
  so we put it back to a real NaN.
- NaN → replaced by the **mode** (most frequent value) of the training set.
- Case: no value at all → "?".

### Encoding nominal variables
```python
codes = np.column_stack([pd.Categorical(Xc[c]).codes for c in cat])
n_values = [len(pd.Categorical(Xc[c]).categories) for c in cat]
```
- **Integer codes** for Naive Bayes: `{red, green, blue}` → 0, 1, 2.
  NB only counts frequencies, so codes are fine.
- `n_values` = number of possible values per variable (needed for Laplace).

```python
onehot = pd.get_dummies(Xc, prefix_sep="=", dtype=float)
X_all = pd.concat([Xn, onehot], axis=1)
```
- **One-hot** for k-NN and trees: `colour` becomes 3 columns
  `colour=red`, `colour=green`, `colour=blue` with 0/1.
- Why not 0/1/2 for k-NN? Because the distance would say "red is closer to
  green than to blue", which is false: categories have no order. With
  one-hot, any two different categories are at the same distance.
- `X_all` = numeric + one-hot columns → the final matrix.

```python
return dict(classes=…, k=…, y=…, tr=…, te=…, X=…, names=…,
            Xnum=…, Xcat=codes, n_values=…, num=…, cat=…)
```
Everything is returned in one dictionary `P`:
`X` (for k-NN/trees), `Xnum` + `Xcat` (for Naive Bayes), `y`, the split.

---

## Part C — Shared helpers (algorithms/common.py)

### `train_test_split` (lines 23–27)
```python
idx = np.random.default_rng(seed).permutation(n)   # shuffle 0..n-1
n_test = int(round(test_ratio * n))                 # e.g. 20 % of 150 = 30
return idx[n_test:], idx[:n_test]                   # train, test
```
Random draw without replacement: shuffle the row numbers, the first 20 %
go to test, the rest to training. Same seed → same shuffle.

### `zscore` (lines 30–34)
```python
mu, sigma = X_train.mean(axis=0), X_train.std(axis=0)
sigma[sigma == 0] = 1.0
return (X_train - mu) / sigma, (X_test - mu) / sigma
```
- μ and σ computed on the **training set only**, then applied to both.
- **Case:** constant column (σ = 0) → we'd divide by 0; we set σ = 1 so the
  column stays as it is.

### `confusion_matrix` (lines 37–41)
```python
cm = np.zeros((k, k), dtype=int)
np.add.at(cm, (y_true, y_pred), 1)
```
For each test example, add 1 in cell [true class, predicted class].
The diagonal = correct predictions.

### `evaluate` (lines 44–67)
```python
tp = np.diag(cm)               # true positives of each class (diagonal)
fp = cm.sum(axis=0) - tp       # column c minus diagonal: predicted c but wrong
fn = cm.sum(axis=1) - tp       # row c minus diagonal: real c but missed
p = tp / (tp + fp)             # precision per class
r = tp / (tp + fn)             # recall per class
f = 2 * p * r / (p + r)        # F1 per class
```
- `np.where(… > 0, …, 0.0)`: **case** of a class never predicted
  (tp + fp = 0) → precision = 0 instead of dividing by zero.
- Returns: Accuracy = diagonal / total, and Precision/Recall/F1 = **macro
  average** (mean over classes) + per-class values + the matrix.

---

## Part D — Display (supervised.py, lines 65–90)
- `_metrics`: the 4 numbers at the top.
- `_cm_fig`: confusion matrix as a heatmap (rows = Réel, columns = Prédit).
- `_results_block`: metrics + matrix + table per class with "Effectif test"
  (= number of test examples of that class, sum of the row).

## Part E — "Comparaison" tab (lines 352–362)
The 4 results (k-NN, NB, C4.5, CART) are put in one table and one bar
chart. Since all used the **same `P`** (same split, same preparation),
the comparison is fair.
