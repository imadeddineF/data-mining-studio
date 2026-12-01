# 05 — TP3: Decision trees (C4.5 by hand, CART with scikit-learn)

## The idea
A tree = a sequence of yes/no questions on the variables:

```
bmi <= 26.5
│   s5 <= 4.6  → class Low
│   s5 >  4.6  → class High
bmi > 26.5     → class High
```
Built **top-down, recursively**: at each node, choose the question that
best separates the classes, split the data in two, and repeat in each part.
Stop when the node is **pure** (one class), too deep, or no question helps.

### Measuring "well separated"
- **Entropy**: `H(S) = −Σ pₖ log₂ pₖ`. 0 = pure, max = all classes mixed.
- **Information gain** of a split S → S₁, S₂:
  `Gain = H(S) − |S₁|/|S|·H(S₁) − |S₂|/|S|·H(S₂)` = how much disorder decreases.
- **Gain ratio** (C4.5) = `Gain / SplitInfo`, with
  `SplitInfo = −Σ |Sᵢ|/|S| · log₂(|Sᵢ|/|S|)`.
  The gain alone favours splits into many small parts; dividing by SplitInfo
  penalizes them.
- **Gini** (CART): `1 − Σ pₖ²`, the same role as entropy, faster.

### Pruning (against overfitting)
A full tree learns the noise of the training set. Pruning cuts branches:
- **C4.5 — pessimistic error**: on each node, estimate the error with a
  pessimistic upper bound (confidence CF = 25 %). If a leaf would make no
  more (pessimistic) errors than the subtree → replace the subtree by a leaf.
- **CART — cost-complexity**: minimize `error + α × number of leaves`;
  α chosen by **cross-validation**.

---

## The code — algorithms/decision_tree.py

### `entropy` (lines 192–197)
```python
n = counts.sum(axis=-1, keepdims=True)          # total per row
p = np.divide(counts, n, out=zeros, where=n > 0)  # proportions (0 if empty)
logp = np.log2(p, out=zeros, where=p > 0)         # log2(0) avoided: 0·log 0 = 0
return -(p * logp).sum(axis=-1)
```
Works on one count vector **or many at once** (one per possible threshold).

### `best_split` — choosing the question (lines 200–252)
Numeric variables → binary question `x_f <= t`.

```python
H = entropy(np.bincount(y, minlength=n_classes))   # entropy of the node
onehot = np.eye(n_classes, dtype=int)[y]           # class of each row as 0/1 vector
n_left = np.arange(1, n)[:, None]                  # cut after row i → i rows on the left
w = n_left / n                                     # weight of the left part
size_ok = (n_left >= min_leaf) & (n - n_left >= min_leaf)   # each branch ≥ min_leaf examples
feats = np.flatnonzero(X.max(axis=0) > X.min(axis=0))      # skip constant columns
```
- **Case:** a constant column can't split anything (e.g. MNIST border
  pixels always 0) → skipped, saves time.

Trick to test **all thresholds at once** for a variable:
```python
order = np.argsort(X[:, fs], axis=0)                   # sort the rows by the variable
x = np.take_along_axis(X[:, fs], order, axis=0)        # sorted values
left = np.cumsum(onehot[order], axis=0)[:-1]           # class counts on the left of each cut
right = left[-1] + onehot[order[-1]] - left            # total − left = right
```
After sorting, cutting after row i puts rows 0..i on the left. The class
counts on the left are a **cumulative sum** → all cuts computed in one step.
(Done by blocks of columns at once, for speed.)

```python
valid = (x[1:] != x[:-1]) & size_ok
```
- You can only cut **between two different values** (cutting between 5 and 5
  is meaningless),
- and each side must have ≥ `min_leaf` examples.

```python
gain = H - w * entropy(left) - (1 - w) * entropy(right)   # information gain of each cut
gain = np.where(valid, gain, -1.0)                         # invalid cuts eliminated
best = np.argmax(gain, axis=0)                             # best threshold for each variable
```
For each variable: best threshold by **gain**, then:
```python
split_info = -(wi * np.log2(wi) + (1 - wi) * np.log2(1 - wi))
candidates.append((g, g / split_info, f, (x[i] + x[i + 1]) / 2))
```
- Gain ratio of that cut. Threshold = **midpoint** between the two values.

```python
mean_gain = np.mean([c[0] for c in candidates])
_, ratio, f, t = max((c for c in candidates if c[0] >= mean_gain), key=lambda c: c[1])
```
**Quinlan's rule** (original C4.5): gain ratio can favour a useless split
with a tiny SplitInfo. So only variables with a gain **≥ average gain** may
compete, and among them the best **gain ratio** wins.
Returns `None` if no variable gives a positive gain → the node becomes a leaf.

### `pessimistic_errors` (lines 255–264)
```python
CF, Z = 0.25, 0.69
if e == 0: return n * (1 - CF ** (1 / n))
f = e / n
u = (f + Z²/2n + Z·√(f/n − f²/n + Z²/4n²)) / (1 + Z²/n)
return n * u
```
- Upper bound of the true error rate (binomial confidence interval) for a
  node with n examples and e errors. Small nodes get a large penalty.
- Case e = 0: special formula (an empty bound would give 0).

### `class C45` (lines 267–338)
A node is a **dictionary**: a leaf has `class`, `n`, `errors`; an internal
node also has `feature`, `threshold`, `left`, `right`.

**`_build` (recursive)**
```python
counts = np.bincount(y, minlength=self.k)
node = {"class": counts.argmax(), "n": len(y), "errors": len(y) - counts.max()}
if node["errors"] == 0 or depth >= self.max_depth:
    return node                     # pure or too deep → leaf
split = best_split(X, y, self.k, self.min_leaf)
if split is None:
    return node                     # no useful question → leaf
_, f, t = split
go_left = X[:, f] <= t
node.update(feature=f, threshold=t,
            left=self._build(X[go_left], y[go_left], depth + 1),
            right=self._build(X[~go_left], y[~go_left], depth + 1))
```
- Each node stores its majority class: if it becomes a leaf (or after
  pruning), that's its prediction.
- 3 stop cases: pure, max depth, no useful split.

**`_prune` (bottom-up)**
```python
if "feature" not in node: return node               # leaf: nothing to do
node["left"], node["right"] = self._prune(left), self._prune(right)   # children first
if pessimistic_errors(node["n"], node["errors"]) <= self._subtree_errors(node):
    return {class, n, errors}                       # replace subtree by a leaf
```
`_subtree_errors` = sum of the pessimistic errors of all its leaves.
Bottom-up: prune the children first, then decide for the parent.

**`predict`**: for each example, start at the root, go left if
`x[feature] <= threshold` else right, until a leaf → its class.

**`to_text`**: draws the tree as text (shown in the app).

---

## The interface — supervised.py

### CART `_fit_cart` (lines 226–242)
```python
full = DecisionTreeClassifier(criterion="gini").fit(X_tr, y_tr)     # full tree
alphas = full.cost_complexity_pruning_path(X_tr, y_tr).ccp_alphas[:-1]
```
- `cost_complexity_pruning_path`: all the α values where the pruned tree
  changes. The last one (`[:-1]` removes it) gives a single leaf.
- More than 20 α → 20 taken evenly (speed).
```python
cv = min(5, smallest class size)
scores = [cross_val_score(DecisionTreeClassifier(ccp_alpha=a), X_tr, y_tr, cv=cv).mean() for a in alphas]
best = alphas[argmax(scores)]
pruned = DecisionTreeClassifier(ccp_alpha=best).fit(X_tr, y_tr)
```
- For each α: **cross-validation** on the training set (split it in 5,
  train on 4, test on 1, 5 times) → mean accuracy. Best α → final tree.
- **Case:** a class with fewer than 5 examples → fewer folds (a fold
  needs at least one example of each class).
- **Case:** pruning off or tiny dataset → the full tree is used.

### `_tab_trees` (lines 245–285)
Parameters: pruning on/off, min examples per branch, max depth.
Trains C4.5 and CART on the same one-hot matrix `P["X"]`, shows for each:
number of leaves before/after pruning, metrics, confusion matrix, the tree
as text; for CART also the curve accuracy vs α.
`@st.cache_data` / `@st.cache_resource`: a tree is rebuilt only if its data or
parameters change (C4.5 on MNIST takes several seconds).

## Oral summary
"The tree is built recursively. For each variable, I sort the values and
compute the class counts for all thresholds with a cumulative sum, so I get
the information gain of every cut at once. C4.5 picks the threshold by gain
and the variable by gain ratio, among variables with above-average gain.
Stops: pure node, max depth, no useful split. Then pessimistic pruning
bottom-up with CF = 25 %. CART uses Gini, and its α is chosen by cross-validation."
