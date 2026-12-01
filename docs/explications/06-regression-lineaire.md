# 06 — TP4: Simple and multiple linear regression

## The idea
Predict a **continuous number** (Diabetes: disease progression after 1 year).

- **Simple**: one variable, a straight line `Y = aX + b`
  - `a` = slope: change of Y when X increases by 1,
  - `b` = intercept: value of Y when X = 0.
- **Multiple**: all variables, `Y = b₀ + b₁X₁ + … + bₙXₙ`;
  `bⱼ` = effect of +1 on Xⱼ **with the other variables fixed**.

**Least squares (OLS):** choose the coefficients that minimize
`Σ (yᵢ − ŷᵢ)²`. Closed-form solutions:
- simple: `a = cov(X, Y) / var(X)`, `b = Ȳ − a·X̄`
- multiple: `β = (XᵀX)⁻¹ Xᵀy` (with a column of 1s for b₀)

---

## The code — algorithms/linear_regression.py (lines 341–367)

### `ols_simple`
```python
a = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
return float(a), float(y.mean() - a * x.mean())
```
- `np.cov(x, y)` gives the 2×2 matrix [[var x, cov], [cov, var y]];
  `[0, 1]` = cov(X, Y).
- `ddof=1` on both: same convention (divide by n−1) so it's consistent.
- b: the line passes through the mean point (X̄, Ȳ).

### `ols_multiple`
```python
A = np.column_stack([np.ones(len(X)), X])     # add a column of 1s
beta = np.linalg.lstsq(A, y, rcond=None)[0]
return float(beta[0]), beta[1:]                # b0, then b1..bn
```
- The column of 1s: its coefficient is b₀ (since b₀ × 1 = b₀).
- `lstsq` solves the same least-squares problem as `(XᵀX)⁻¹Xᵀy` but in a
  **numerically stable** way. **Case:** strongly correlated variables
  (s1 and s2 at 0.90 in Diabetes) make XᵀX almost non-invertible → the
  direct inverse would give huge wrong coefficients.

### `regression_metrics`
```python
err = y - y_hat
mse = np.mean(err ** 2)                     # MSE
ss_tot = np.sum((y - y.mean()) ** 2)        # total variance
MAE = np.mean(np.abs(err)); RMSE = √mse
R² = 1 − Σerr² / ss_tot
```
- **R²**: 1 = perfect; 0 = no better than always predicting the mean;
  can be negative if worse than the mean.
- **Case:** constant target (ss_tot = 0) → R² = 0 instead of dividing by 0.

---

## The interface — src/pages/regression.py

### Configuration (lines 46–75)
```python
num = _numeric(df)          # numeric columns only (categorical excluded)
if len(num) < 2: st.info(...); return
```
**Case:** regression needs a numeric target + at least one numeric variable.

```python
default_t = num.index("target") if "target" in num else len(num) - 1
```
Target: `target` if it exists (Diabetes), otherwise the last numeric column.

```python
data = df[features + [target]].dropna().reset_index(drop=True)
if len(data) < 10: st.error(...); return
```
**Case:** missing values → incomplete rows are removed (and their count is
displayed). Fewer than 10 complete rows → stop.

```python
tr, te = A.train_test_split(len(data), test_ratio, seed)
Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]
corr = pd.Series({f: np.corrcoef(Xtr[:, j], ytr)[0, 1] for j, f in enumerate(features)}).fillna(0)
```
- Same random split as the classification tab (80/20, seed).
- Pearson correlation of each variable with the target, **on training only**.
  `.fillna(0)`: case of a constant variable (correlation undefined).

### Tab "Exploration" (lines 84–93)
Bar chart of the correlations (blue = positive, grey = negative) + stats
(mean, median, std, min, max) — the TP's exploration step.

### Tab "Régression simple" (lines 95–128)
```python
best = corr.abs().idxmax()            # variable most correlated (in absolute value)
xname = st.selectbox("Variable X", features, index=features.index(best))
a, b = A.ols_simple(Xtr[:, j], ytr)   # learn on training
pred_s = a * Xte[:, j] + b            # predict the test set
m_s = A.regression_metrics(yte, pred_s)
```
- Default X = the most correlated variable (BMI on Diabetes), as in the TP.
- Shows: the equation, the interpretation of a, the metrics, the scatter
  plot (training in blue, test in another colour) with the line, and the
  first 10 test predictions with their error.

### Tab "Régression multiple" (lines 130–164)
```python
b0, coefs = A.ols_multiple(Xtr, ytr)
pred_m = b0 + Xte @ coefs              # ŷ = b0 + Σ bj·xj for every test row
```
**Standardized coefficients:**
```python
Ztr, _ = A.zscore(Xtr, Xte)
_, std_coefs = A.ols_multiple(Ztr, ytr)
```
- Raw coefficients **can't be compared** (age in years, s5 is a log…).
- Same regression on z-scored variables → each coefficient = effect of
  **+1 standard deviation** → comparable → ranking of importance (table +
  bar chart, sorted by absolute value).

```python
flips = [f for f in features if sign(std coef) != sign(correlation) and |corr| > 0.1]
```
**Multicollinearity detection:** if a variable's coefficient has the
**opposite sign** of its simple correlation (e.g. s3: correlation −0.39 but
coefficient positive), the variables are correlated with each other and
share the effect → a warning is displayed.

### Tab "Évaluation & comparaison" (lines 166–203)
1. Table MAE / MSE / RMSE / R² simple vs multiple, and the "actual vs
   predicted" plots (perfect = on the diagonal).
2. **Classification metrics** (the TP asks for Accuracy, Precision, Recall,
   F1, confusion matrix — which only exist for classes):
   ```python
   thr = np.median(ytr)                        # threshold = TRAINING median
   y_cls = (yte > thr).astype(int)             # real: 1 = "Élevé", 0 = "Bas"
   res_s = A.evaluate(y_cls, (pred_s > thr).astype(int), 2)
   res_m = A.evaluate(y_cls, (pred_m > thr).astype(int), 2)
   ```
   Same threshold for actual values and predictions; median of the training
   set (not of the test → no leakage) and gives two balanced classes.
3. Summary table + bar chart with everything.

**Results on Diabetes** (your notebook's split): simple R² ≈ 0.23,
multiple R² ≈ 0.45; multiple is better on all metrics. In the app the split
is a different random draw (seed 43), so the numbers differ slightly, but
the conclusion is the same.

## Oral summary
"Simple regression: a = cov/var and b = Ȳ − aX̄, on the most correlated
variable. Multiple: least squares with a column of 1s for the intercept,
solved with lstsq for stability because variables are correlated. I compare
importance with standardized coefficients and detect multicollinearity when
a sign flips. I evaluate with MAE, RMSE and R², and for the classification
metrics I split the target at the training median into high/low."
