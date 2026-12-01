# 04 — TP2: Naive Bayes

## The idea
Bayes' theorem:

    P(c | x) = P(c) · P(x | c) / P(x)

- `P(c)` = **prior**: proportion of class c in the training set.
- `P(x | c)` = **likelihood**: how probable these values are in class c.
- `P(x)` is the same for all classes → ignored; we just take the **max**.

**"Naive"**: we assume the variables are **independent given the class**, so

    P(x | c) = P(x₁ | c) · P(x₂ | c) · … · P(xₙ | c)

**Logs**: multiplying many small probabilities gives numbers so small the
computer rounds them to 0 (**underflow**). So we **add logarithms** instead:

    score(c) = log P(c) + Σⱼ log P(xⱼ | c)      → predicted class = argmax

Three versions depending on the variable type:
| Type | Model of P(xⱼ \| c) |
|---|---|
| Numeric | Normal law N(mean, variance) of the class → **GaussianNB** |
| Nominal | Frequency + Laplace smoothing → **CategoricalNB** |
| Word counts (SMS) | Frequency of each word in the class → **MultinomialNB** |

---

## The code — algorithms/naive_bayes.py

### `GaussianNB` (lines 111–128)
```python
self.prior = np.array([(y == c).mean() for c in range(n_classes)])
```
`(y == c).mean()` = proportion of True = proportion of class c → P(c).

```python
self.mean = np.array([X[y == c].mean(axis=0) for c in range(n_classes)])
self.var  = np.array([X[y == c].var(axis=0)  for c in range(n_classes)])
```
For each class: mean and variance of **each variable**, on the rows of that
class only. Result: tables K × d (classes × variables).

```python
self.var += 1e-9 * X.var(axis=0).max() + 1e-12
```
**Case:** a variable constant inside a class (variance 0) → division by 0
in the formula. We add a tiny value (same trick as scikit-learn).

```python
ll = -0.5 * np.log(2 * np.pi * self.var)[None, :, :] \
     - (X[:, None, :] - self.mean[None, :, :]) ** 2 / (2 * self.var[None, :, :])
return ll.sum(axis=2)
```
- Log of the normal density: `log N(x | m, v) = −½·log(2πv) − (x − m)² / (2v)`.
- `[None, :, :]` / `[:, None, :]`: broadcasting into an array
  (n examples × K classes × d variables) → all computed at once.
- `.sum(axis=2)`: sum over the variables (= the product of probabilities, in log).

```python
def predict(self, X):
    return np.argmax(np.log(self.prior) + self.log_likelihood(X), axis=1)
```
log prior + log likelihood, then the class with the max score.

### `CategoricalNB` (lines 131–151)
```python
for j, m in enumerate(n_values):                  # for each nominal variable j with m values
    counts = np.array([np.bincount(X[y == c, j], minlength=m) for c in range(n_classes)])
    self.log_p.append(np.log((counts + 1) / (counts.sum(axis=1, keepdims=True) + m)))
```
- `counts[c, v]` = number of class-c examples where variable j = value v.
- **Laplace smoothing**: `P(v | c) = (count + 1) / (n_c + m)`.
  **Case handled:** a value never seen with class c would give P = 0, and
  one zero cancels the whole product (log(0) = −∞). +1 avoids that.
  Adding m to the denominator keeps the probabilities summing to 1.

```python
def log_likelihood(self, X):
    return sum(table[:, X[:, j]].T for j, table in enumerate(self.log_p))
```
For each variable, read in its table the log-probability of the observed
value, for every class; add them over variables.

### `MixedNB` (lines 154–172) — what the app uses
```python
self.g = GaussianNB().fit(X_num, ...)    if X_num.shape[1] else None
self.c = CategoricalNB().fit(X_cat, ...) if X_cat.shape[1] else None
```
Real datasets mix numeric and nominal (hypothyroid: age + t/f values).
Thanks to independence, the two log-likelihoods simply **add**:
```python
score = log(prior)  (+ gaussian part)  (+ categorical part)
return np.argmax(score, axis=1)
```
**Case:** dataset with only numeric (or only nominal) variables → the
missing part is `None` and skipped.

### `MultinomialNB` (lines 175–186) — the SMS demo
```python
counts = np.array([X[y == c].sum(axis=0) for c in range(n_classes)])   # total of each word per class
self.log_p = np.log((counts + 1) / (counts.sum(axis=1, keepdims=True) + X.shape[1]))
```
- `P(word | c) = (occurrences of the word in c + 1) / (total words in c + V)`,
  V = vocabulary size (Laplace again).
- Prediction: `log P(c) + Σ count(word) · log P(word | c)` = a single
  matrix product `X @ log_p.T` (works on sparse matrices).

---

## The interface — supervised.py

### `_tab_nb` (lines 143–174)
```python
model = A.MixedNB().fit(P["Xnum"][tr], P["Xcat"][tr], P["y"][tr], P["k"], P["n_values"])
pred = model.predict(P["Xnum"][te], P["Xcat"][te])
res = A.evaluate(P["y"][te], pred, P["k"])
```
Uses the **numeric** columns + **integer codes** (not one-hot) from `_prepare`.
The expander "Paramètres appris" shows what the model memorized: the priors
P(c), and the mean and variance per class (12 first variables).

### SMS demo `_run_sms` (lines 177–193)
```python
sms = pd.read_csv(SMS_FILE, sep="\t", header=None, names=["label", "message"], quoting=3)
y = (sms["label"] == "spam").astype(int)            # spam = 1, ham = 0
vec = CountVectorizer()
X_tr = vec.fit_transform(messages of training)        # vocabulary learned on TRAINING only
X_te = vec.transform(messages of test)                # unknown words of test ignored
```
- **Bag of words**: each SMS = vector of word counts.
- `quoting=3`: ignore quotes (SMS contain `"` that would break reading).
- Compares GaussianNB (assumes normal law — bad for counts that are almost
  always 0) and MultinomialNB (made for counts) → MultinomialNB is much better.
- `@st.cache_data`: computed once, result kept.

## Oral summary
"Naive Bayes applies Bayes' theorem assuming independent variables. I add
logs to avoid underflow. Numeric variables follow a Gaussian with the
class's mean and variance; nominal ones use frequencies with Laplace
smoothing so an unseen value doesn't give zero. For mixed data I add the two
log-likelihoods. For SMS, bag-of-words + multinomial model."
