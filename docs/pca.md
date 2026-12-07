# PCA (Milestone 2)

PCA (principal component analysis) replaces the 69 preprocessed columns with a
smaller number of new columns, called *components*. Each component is a weighted
mix of the original columns. The first component keeps the most variance, the
second the next most, and so on.

| File | What it contains |
|---|---|
| `src/features/pca.py` | `make_pca_pipeline` and `add_pca`, the reusable PCA step |
| `src/features/pca_analysis.py` | `analyze_pca(task)`: how many components to keep, with a plot and a table |
| `outputs/pca/figures/`, `outputs/pca/tables/` | results on H2 (see below) |
| `tests/test_pca.py` | tests on synthetic data |

## Using the PCA step

### `make_pca_pipeline(task, n_components, random_state=42)`

Returns `Pipeline([("prep", get_pipeline_for_task(task)), ("pca", PCA(...))])`.
Use it when you only need the reduced features, for example for clustering or plots.

```python
from src.features.pca import make_pca_pipeline

pca_pipe = make_pca_pipeline("regression", n_components=25).fit(X_train)   # train only!
Z_train = pca_pipe.transform(X_train)   # shape (n_rows, 25)
```

### `add_pca(model_pipeline, n_components, random_state=42)`

Takes your own model pipeline, which must have a step named `"prep"`. It returns a
**new** pipeline with `("pca", PCA(...))` placed right after `"prep"`. Your original
pipeline is not changed.

```python
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from src.features.pca import add_pca
from src.preprocessing.pipeline import get_pipeline_for_task

pipe = Pipeline([("prep", get_pipeline_for_task("regression")), ("model", Ridge())])
pipe_pca = add_pca(pipe, n_components=25)      # steps: prep -> pca -> model
```

In both functions, `n_components` can be:

- an **int**: keep exactly that many components;
- a **float** between 0 and 1: keep as many components as needed for that share of the variance (`0.95` means 95%);
- `None`: keep all components (used by the analysis).

Because PCA is a step inside the pipeline, it is refit on the training part of every
CV fold, just like the scaler, so it does not leak information between folds.

**No dense-conversion step is needed.** The team preprocessor already returns a
dense numpy array, because its one-hot encoder uses `OneHotEncoder(sparse_output=False)`.
This was checked on the real train splits. If the preprocessor is ever changed to
output a sparse matrix, a step that converts it to dense would have to go before PCA.

### Tuning k together with the model

You can try several values of `n_components` with the shared experiment helper.
See `docs/experiment_helper.md`.

```python
from src.tuning.experiment import run_experiment
run_experiment("ridge_pca", pipe_pca,
               {"pca__n_components": [10, 18, 25, 40], "model__alpha": [0.1, 1, 10]},
               X_train, y_train, scoring="neg_mean_absolute_error", cv=None, task="regression")
```

## How the number of components was chosen

Run the analysis with:

```
python -m src.features.pca_analysis
```

For each task it:

1. Cleans the data and adds the engineered features **exactly like the baselines**. Regression also uses `clean_for_regression`.
2. Calls `split_data(df, task)` and **drops the test split**.
3. Fits the team preprocessor and a PCA with all components on **`X_train` only**.
4. Reads `explained_variance_ratio_` (each component's share of the variance) and adds the shares up into a cumulative curve.
5. **Rule:** recommends the **smallest k whose cumulative explained variance is at least 95%**. The 90% point is reported too.

The two tasks are analyzed separately because their feature sets differ:
classification also uses `ADR`, and regression removes more rows during cleaning.

## Results on H2 (train splits)

| | Regression (ADR) | Classification (IsCanceled) |
|---|---|---|
| Train rows | 41,856 | 42,619 |
| Raw feature columns | 28 | 29 |
| Columns after preprocessing (PCA input) | 69 | 69 |
| Variance in PC1 | 15.1% | 15.4% |
| Variance in first 10 components | 71.9% | 70.2% |
| k for 90% | 18 | 19 |
| **k for 95% (recommended)** | **25** (95.1%) | **26** (95.3%) |

So 95% of the variance fits in about 25 columns instead of 69, roughly 63% fewer.
The variance is spread out: no single component dominates, and PC1 holds only about 15%.
That is why around 18–26 components are needed rather than 2 or 3.

- Plots: `outputs/pca/figures/pca_explained_variance_regression.png`,
  `outputs/pca/figures/pca_explained_variance_classification.png`
- Tables: `outputs/pca/tables/pca_regression_summary.csv`,
  `outputs/pca/tables/pca_classification_summary.csv`

The table columns are `task`, `n_train_rows`, `n_raw_features`, `n_input_features`
(the columns PCA receives), `components_90`, `components_95`, `var_pc1`…`var_pc10`
(each component's own share) and `cum_var_pc10` (the share of the first 10 together).

## Caveats

1. **PCA keeps variance, not predictive power.** Components are chosen only by how
   much the features vary; the target is never used. A low-variance direction can
   still matter a lot for ADR or cancellations. So the 95% rule only gives a
   *starting point*. The real decision is to put `pca__n_components` in the search
   grid (see above) and compare CV scores with and without PCA. If PCA does not
   improve the score or the speed, don't use it.
2. **The numeric columns dominate the components.** The team preprocessor
   standardizes the numeric columns, so each has variance 1. The binary flags such as
   `HasAgent` count as numeric too. The one-hot columns stay 0/1 and are not scaled,
   so their variance is p·(1−p), which is at most 0.25. As a result the first
   components mostly describe the numeric features, and rare categories add almost
   nothing to the variance. Keep this in mind when you interpret the components.
