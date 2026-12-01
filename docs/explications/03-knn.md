# 03 — TP1: k nearest neighbours (k-NN)

## The idea
No training phase: the model **memorizes** the training examples.
To classify a new point:
1. compute its **Euclidean distance** to every training point:
   `d(a, b) = √Σⱼ (aⱼ − bⱼ)²`
2. keep the **k closest**,
3. **majority vote** among their classes.
4. Tie → the class of the **nearest** neighbour among the tied classes wins.

- k small (1) → very sensitive to noise (overfitting).
- k large → too smooth, minority classes get absorbed.
- Distances → **normalization needed**.

---

## The algorithm — algorithms/knn.py

### `distances` (lines 73–81)
```python
sq = (X_test ** 2).sum(1)[:, None] + (X_train ** 2).sum(1)[None, :] - 2 * X_test @ X_train.T
return np.sqrt(np.maximum(sq, 0.0))
```
- Result: a matrix `D` of size (n_test × n_train); `D[i, j]` = distance
  between test example i and training example j.
- Uses the identity **‖a − b‖² = ‖a‖² + ‖b‖² − 2·a·b**:
  - `(X_test**2).sum(1)` = ‖a‖² for each test row,
  - `(X_train**2).sum(1)` = ‖b‖² for each training row,
  - `X_test @ X_train.T` = all dot products a·b in one matrix product.
  - `[:, None]` / `[None, :]` = broadcasting: column + row → full matrix.
- Why not the direct formula? It would build an n_test × n_train × d array;
  with MNIST (784 pixels) that's several GB. This way is the same result,
  much less memory.
- `np.maximum(sq, 0)`: rounding errors can give −0.0000001 → √ would be NaN.

### `knn_predict` (lines 84–103)
```python
if D is None:
    D = distances(X_test, X_train)
neighbours = np.argsort(D, axis=1)[:, :k]    # indices of the k nearest, nearest first
```
`argsort` sorts each row by distance and returns the **positions**; `[:, :k]`
keeps the first k.

```python
for row in neighbours:
    classes = y_train[row]                               # classes of the k neighbours
    votes = np.bincount(classes, minlength=n_classes)    # votes per class
    tied = np.flatnonzero(votes == votes.max())          # classes with the max vote
    if len(tied) == 1:
        preds.append(tied[0])                            # clear winner
    else:
        preds.append(next(c for c in classes if c in tied))   # tie
```
- `bincount`: counts the votes. Example: neighbours' classes [0, 2, 0] →
  votes [2, 0, 1] → class 0 wins.
- **Tie**: e.g. k = 4, classes [1, 0, 0, 1] → 2 votes each. We go through the
  neighbours **from nearest to farthest** and take the first one whose
  class is in the tie → class 1 (the nearest neighbour is class 1).

---

## The interface — supervised.py `_tab_knn` (lines 96–137)

```python
k = number_input("k (voisins)", 1, 50, 5)
norm = checkbox("Normalisation z-score", True)
Xtr, Xte = P["X"][P["tr"]], P["X"][P["te"]]         # one-hot matrix split
if norm:
    Xtr, Xte = A.zscore(Xtr, Xte)                    # μ, σ of training only
```
Z-score on by default: computed on training only (no leakage). If you
already did Min-Max in preprocessing, you can uncheck it.

```python
D = A.distances(Xte, Xtr)                            # computed ONCE
pred = A.knn_predict(Xtr, ytr, Xte, int(k), P["k"], D=D)
res = A.evaluate(yte, pred, P["k"])
```

### "Choix de k" — the curve (lines 119–136)
```python
for kk in range(1, k_max + 1):                       # k = 1 … 25
    r = A.evaluate(yte, A.knn_predict(..., kk, ..., D=D), P["k"])
best = int(curve["F1-score"].idxmax())
```
- Tries every k from 1 to 25 and plots Accuracy / Precision / Recall / F1.
- The distance matrix doesn't depend on k → computed once and **reused**
  (`D=D`), so the 25 tries are fast.
- The best k (by F1) is marked with a dashed line.
- `k_max = min(25, len(ytr))`: case of a tiny training set.

## Oral summary
"k-NN memorizes the training set. For a test point I compute all the
Euclidean distances with a vectorized formula, keep the k closest with
argsort, and vote with bincount; ties go to the nearest neighbour. I
normalize with z-score using the training statistics only, and I plot the
scores for k from 1 to 25 to choose k."
