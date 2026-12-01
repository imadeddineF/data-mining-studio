# 01 — Preprocessing, line by line

Files: [src/pages/preprocessing.py](../../src/pages/preprocessing.py) (the "Prétraitement" tab)
and [src/core/utils.py](../../src/core/utils.py) (file reading and shared state).

The flow, in order:

```
Import file ──► raw_df (original copy) + df (working copy)
                   │
                   ▼
   Overview ─► Exploration ─► Cleaning ─► Normalization ─► Visualization
                                  │              │
                                  └── modify df ─┘   (raw_df never changes)
```

---

## Part A — Shared state (`utils.py`, lines 60–79)

```python
def ensure_state() -> None:
    defaults = {
        "raw_df": None,        # Original loaded DataFrame
        "df": None,            # Working DataFrame (after preprocessing)
        "source_name": None,   # File or sample name
        "history": [],         # Log of preprocessing steps applied
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
```
- Streamlit re-runs the whole script on every click, so normal variables
  are lost. `st.session_state` is a dictionary that **survives** re-runs.
- `setdefault` only creates the key if it doesn't exist yet → we never erase
  data that is already loaded.
- `raw_df` / `df`: **two copies**. Cleaning and normalization modify `df` only,
  so we can always go back to the original.
- `history`: the list of transformations, shown in "Historique".

```python
def log_step(message):            # adds one line to the history
    st.session_state.history.append(message)

def reset_working_df():           # "Réinitialiser" button
    if st.session_state.raw_df is not None:
        st.session_state.df = st.session_state.raw_df.copy()   # back to the original
        st.session_state.history = []                          # empty the history
```
`.copy()` matters: without it, `df` and `raw_df` would be the **same object**
and modifying one would modify the other.

---

## Part B — Reading files (`utils.py`)

### B1. Choosing the reader by extension (lines 108–123)
```python
def load_uploaded_file(file):
    name = file.name.lower()                      # ".CSV" and ".csv" treated the same
    if name.endswith(".csv"):  return pd.read_csv(file)
    if name.endswith(".tsv") or name.endswith(".txt"):
        return pd.read_csv(file, sep="\t")        # tab-separated
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(file)
    if name.endswith(".json"):    return pd.read_json(file)
    if name.endswith(".parquet"): return pd.read_parquet(file)
    if name.endswith(".arff"):    return load_arff(file)
    raise ValueError(f"Unsupported file type: {file.name}")
```
**Case handled:** unknown extension → an error is raised; the import
section catches it and displays a message instead of crashing (see C1).

### B2. `load_arff` (lines 90–102)
```python
if hasattr(source, "read"): text = source.read()       # uploaded file object
else:                       text = Path(source).read_bytes()   # a path on disk
if isinstance(text, bytes):
    text = text.decode("utf-8", errors="replace")
return read_arff(text)
```
- Accepts either an uploaded file or a path.
- `errors="replace"`: if the file has a badly encoded character, it is
  replaced by `�` instead of making the whole reading fail.

### B3. `read_arff` — the ARFF parser (lines 126–168)

An ARFF file looks like this:
```
@relation hypothyroid
@attribute age numeric
@attribute 'on thyroxine' {f,t}
@attribute class {negative,compensated_hypothyroid}
@data
41,f,negative
?,t,compensated_hypothyroid        ← ? = missing value
```

```python
names = []          # column names, in order
nominal = {}        # nominal column → list of its allowed values
attr_re = re.compile(r"@attribute\s+('[^']*'|\"[^\"]*\"|\S+)\s+(.+)", re.I)
```
- The regular expression reads `@attribute <name> <type>`.
- The name can be `'between quotes'` (with spaces, e.g. `'on thyroxine'`),
  `"double quotes"` or a single word (`\S+`). `re.I` = case-insensitive
  (`@ATTRIBUTE` works too).
- **Bug fixed earlier:** before, a quoted name with spaces was cut at the
  space, which created duplicate columns on hypothyroid.

```python
for i, raw in enumerate(lines):
    line = raw.strip()
    if not line or line.startswith("%"):   # empty line or comment → skip
        continue
    if line.lower().startswith("@data"):   # end of header
        data_start = i + 1
        break
    m = attr_re.match(line)
    if m:
        attr = m.group(1).strip("'\"")     # remove the quotes from the name
        kind = m.group(2).strip()          # "numeric", "real", "{a,b,c}"…
        names.append(attr)
        if kind.startswith("{"):           # nominal: keep the list of values
            nominal[attr] = [v.strip().strip("'\"") for v in kind.strip("{}").split(",")]
```
Header reading: we go line by line until `@data`. For each attribute, we
note its name; if its type is `{…}`, it is **nominal** and we keep its values.

```python
if data_start is None or not names:
    raise ValueError("Fichier ARFF invalide …")       # no @data or no attribute
body = "\n".join(lines[data_start:])
if body.lstrip().startswith("{"):
    raise ValueError("Le format ARFF creux (sparse) n'est pas pris en charge.")
```
**Cases handled:** invalid file → clear message; *sparse* ARFF
(`{0 1, 5 3}` format) → not supported, so we say so instead of reading garbage.

```python
df = pd.read_csv(StringIO(body), header=None, names=names,
                 na_values="?",               # ?  → NaN (missing value)
                 comment="%",                 # comments inside data ignored
                 quotechar="'",               # values like 'a b' kept as one value
                 skipinitialspace=True,       # "41, f" → "f" without the space
                 dtype={n: str for n in nominal})   # nominal columns read as text
for col, cats in nominal.items():
    df[col] = pd.Categorical(df[col].str.strip(), categories=cats)
```
- The data part is plain CSV, so we reuse pandas' CSV reader.
- **`?` becomes NaN**: that's how missing values enter the app.
- Nominal columns become pandas `Categorical` with the categories from the
  header. Why read them as text first? A nominal column like `{0,1,2,…,9}`
  (MNIST `class`) would otherwise be read as a number, and we want it
  treated as a **class**, not a quantity.
- Numeric columns are automatically converted to float by pandas.

### B4. Built-in datasets — `load_sample` (lines 204–243)
- `arff:…` → ARFF files from TP1 (`data/arff/`).
- `file:…` → CSV files from the TPs (`data/tp/`).
- `mnist` → MNIST is 70 000 rows: we keep a **random sample of 5000** rows
  (`random_state=42` → always the same sample, reproducible).
- `iris`, `wine`, `breast_cancer`, `diabetes` → scikit-learn datasets.
  Lines 238–242: if the dataset has class names (`target_names`), the numeric
  codes 0/1/2 are replaced by the names (`setosa`, `versicolor`…), as a categorical.
- `diabetes_reg` → Diabetes **unscaled** (TP4): real units, continuous target.

---

## Part C — The "Prétraitement" tab (`preprocessing.py`)

### C0. Main function `render` (lines 301–338)
```python
_render_import()                       # always shown
if st.session_state.df is None:        # nothing loaded yet
    empty_state(...); return           # → message, stop here
```
**Case:** no dataset → we show only the import zone and a help message.
Then: "Réinitialiser" button (calls `reset_working_df`), "Exporter CSV"
(downloads the cleaned `df`), the history, then the 5 sections in order.

### C1. Import (lines 32–69)
```python
uploaded = st.file_uploader(..., type=["csv","tsv","txt","xlsx","xls","json","parquet","arff"])
signature = (uploaded.name, uploaded.size) if uploaded is not None else None
if uploaded is not None and signature != st.session_state.get("_uploaded_sig"):
```
**Important case:** the uploaded file stays in the widget. Since Streamlit
re-runs everything on each click, without this check the file would be
**re-read on every click** and erase the cleaning/normalization already
done. The signature (name, size) lets us read it **only once**.

```python
    try:
        df = load_uploaded_file(uploaded)
        st.session_state.raw_df = df.copy()      # original
        st.session_state.df = df.copy()          # working copy
        st.session_state.source_name = uploaded.name
        st.session_state.history = [f"Chargé `{uploaded.name}` (...)"]   # new history
        st.session_state._uploaded_sig = signature
        st.rerun()                               # redraw the page with the data
    except Exception as e:
        st.error(f"Lecture impossible : {e}. ...")   # bad file → message, no crash
```
Right column: a dropdown with the built-in datasets + "Charger ce jeu"
button, which does the same thing with `load_sample`.

### C2. Overview (lines 75–86)
- 4 indicators: rows, columns, **total missing values**
  (`df.isna().sum().sum()` = count per column, then sum of the columns),
  memory used.
- The first 15 rows (`df.head(15)`).

### C3. Exploration (lines 89–132) — 3 sub-tabs

**Statistiques descriptives**
```python
num = numeric_columns(df)                      # select_dtypes(include=number)
st.dataframe(df[num].describe().T.round(4))   # count, mean, std, min, 25%, 50%, 75%, max
```
`.T` = transpose: one row per variable, easier to read.
For **categorical** columns (`describe` doesn't apply):
- `unique` = number of distinct values,
- `top` = most frequent value (the mode),
- `freq` = how many times it appears.
**Case:** a column entirely empty → `if df[c].notna().any()` avoids an error
(`None` / `0` shown instead).

**Types de données**: for each column: its type (float64, category, object…),
number of non-null values, null values and distinct values. Useful to spot
a numeric column wrongly read as text.

**Valeurs manquantes**
```python
miss = df.isna().sum()                     # missing count per column
miss = miss[miss > 0].sort_values()        # keep only columns that have some
```
If none → green message. Otherwise a horizontal bar chart.

### C4. Cleaning — missing values (lines 138–202)
```python
total_missing = int(df.isna().sum().sum())
if total_missing == 0:
    st.success("..."); return               # nothing to clean → section hidden
```
The user chooses a **strategy** and optionally **columns** (empty = all).

```python
target = target_cols or df.columns.tolist()   # empty list → all columns
before = df.isna().sum().sum()                # count before, for the report
new_df = df.copy()                            # work on a copy
```

| Strategy | Code | What it does / case handled |
|---|---|---|
| Supprimer lignes | `new_df.dropna(subset=target)` | Deletes a row if it has a NaN **in the chosen columns**. Simple but loses data. |
| Supprimer colonnes | `to_drop = [c for c in target if new_df[c].isna().any()]` then `drop` | Deletes only the chosen columns that **really** contain NaN. |
| Imputer — moyenne | `fillna(new_df[c].mean())` | Only if `is_numeric_dtype` → **text columns are skipped** (a mean of text has no meaning). Sensitive to outliers. |
| Imputer — médiane | `fillna(new_df[c].median())` | Same, numeric only. **Robust to outliers**. |
| Imputer — mode | `fillna(new_df[c].mode().iloc[0])` | Most frequent value: works for **all types**, including categorical. `if notna().any()`: an entirely empty column has no mode → skipped. |
| Imputer — valeur fixe | `float(fill_value)` else the text | Tries to convert "0" into the number 0.0; if it's text ("inconnu"), keeps the text. |

```python
st.session_state.df = new_df                     # save the result
after = new_df.isna().sum().sum()
log_step(f"Nettoyage `{strategy}` → {before - after} valeurs traitées (reste {after}).")
```
The number of processed values = before − after, written in the history.

> **Note for the teacher:** in the *supervised* tab, missing values are
> handled **again automatically** with the training median/mode only,
> to avoid information leakage (see file 02). So cleaning here is
> optional for the algorithms.

### C5. Normalization (lines 208–234)
```python
num_cols = numeric_columns(df)
if not num_cols: st.info(...); return          # no numeric column → nothing to do
method = st.radio("Méthode", ["Min-Max [0,1]", "Standardisation (Z-score)"])
target = st.multiselect("Colonnes", num_cols, default=num_cols)   # all by default
...
if apply and target:
    scaler = MinMaxScaler() if method.startswith("Min") else StandardScaler()
    new_df = df.copy()
    new_df[target] = scaler.fit_transform(new_df[target])
    st.session_state.df = new_df
    log_step(...)
```
- **Min-Max**: `x' = (x − min) / (max − min)` → every value between 0 and 1.
- **Z-score**: `x' = (x − μ) / σ` → mean 0, standard deviation 1.
- `fit_transform` = compute min/max (or μ/σ) **then** apply the formula.
- Only numeric columns are proposed → a categorical column (like the class)
  is never normalized by mistake.
- **Case:** a constant column (max = min): scikit-learn avoids division by
  zero and gives 0.

**Why normalize?** Distance between two patients: if `cholesterol` is around
200 and `age` around 50, the distance would almost only depend on cholesterol.
After normalization, each variable weighs the same.

> **Possible teacher question:** "Here you normalize on the whole dataset,
> isn't that leakage?" → The app fits the scaler to the working dataset in
> this tab, and k-NN uses those transformed values. For held-out model
> evaluation, fit the scaler on training rows and use it to transform both
> sets.

### C6. Visualization (lines 240–295) — 4 charts
- **Boxplot**: `df[cols].melt(...)` transforms the table into "long" format
  (one row = variable, value) because the chart expects that. Option
  "Grouper par": one box per category (e.g. per class). Shows median,
  quartiles and **outliers** (points outside the whiskers).
- **Scatter**: X vs Y, optional colour by a column → see if 2 variables are
  related and if the classes are separable.
- **Histogram**: distribution of a variable, number of bins adjustable.
- **Heatmap**: `df.corr()` = Pearson correlation matrix between −1 and 1.
  **Case:** more than 30 numeric columns (MNIST has 784) → we show only the
  first 30, otherwise unreadable and slow.

---

## Summary to say orally

1. The file is read according to its extension; ARFF is parsed by hand:
   header → types, `?` → missing, `{…}` → category.
2. We keep the original (`raw_df`) and a working copy (`df`); everything
   is reversible and logged in the history.
3. Exploration: stats, types, missing values.
4. Cleaning: delete or impute (mean/median for numeric, mode for all, fixed
   value) — each strategy only applies where it makes sense.
5. Normalization Min-Max or Z-score, numeric columns only.
6. Visualization to understand the data before modelling.
