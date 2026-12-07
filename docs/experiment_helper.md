# Experiment helper (Milestone 2)

Use these two functions for every tuning experiment, so all models use the same
cross-validation folds, the same seed, and the same results files.

| Task | Function | Results file | Saved model |
|---|---|---|---|
| regression, classification | `run_experiment` in `src/tuning/experiment.py` | `outputs/{task}_results.csv` | `artifacts/{task}_{name}.joblib` |
| clustering | `run_cluster_experiment` in `src/tuning/cluster_experiment.py` | `outputs/clustering_results.csv` | `artifacts/clustering_{name}.joblib` |

Each call adds **two rows** to the results file: the untuned baseline and the
best tuned setting. Rows are appended, so earlier results are never overwritten.
`artifacts/` is in `.gitignore`, so the saved models are not committed.

## Regression / classification: `run_experiment`

```python
run_experiment(name, pipeline, param_grid, X_train, y_train, scoring, cv, task,
               search="grid", n_iter=None, random_state=42,
               out_dir="outputs", artifact_dir="artifacts")   # defaults: project root
```

| Argument | Meaning |
|---|---|
| `name` | Short model name, used in the CSV and the file name, e.g. `"ridge"`. |
| `pipeline` | Unfitted sklearn `Pipeline`, usually `("prep", ...)` followed by `("model", ...)`. |
| `param_grid` | Same format as for `GridSearchCV`. Keys use the step name, e.g. `"model__alpha"`. |
| `X_train`, `y_train` | **Train split only.** Never pass the test split. |
| `scoring` | A scorer name (`"r2"`) or a dict (`{"mae": "neg_mean_absolute_error", "r2": "r2"}`). With a dict, the **first key is the primary metric**: the search picks and refits the best model with it. |
| `cv` | A splitter, or `None` to use the team splitter `get_cv_splitter(task)`: 5 folds, shuffled, seed 42, stratified for classification. |
| `task` | `"regression"` or `"classification"`. It sets the results file, the file name and the default `cv`. |
| `search` | `"grid"` (`GridSearchCV`, tries every combination) or `"random"` (`RandomizedSearchCV`, tries `n_iter` random combinations, 10 by default). |
| `random_state` | Seed for the default `cv` and for random search. Set your model's own `random_state` inside the pipeline. |

The function does these steps in order:

1. **Baseline:** `cross_validate` on the pipeline exactly as you gave it.
2. **Tuned:** a grid or random search on the same folds. The best setting is then refit on all of `X_train`.
3. It adds both rows to the CSV and saves the refit best pipeline with `joblib`.
4. It **returns** the refit best pipeline.

The baseline and the search use the same folds, so the two rows can be compared directly.

### Example

```python
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from src.preprocessing.pipeline import get_pipeline_for_task
from src.tuning.experiment import run_experiment

pipe = Pipeline([("prep", get_pipeline_for_task("regression")), ("model", Ridge())])
best = run_experiment(
    "ridge", pipe, {"model__alpha": [0.1, 1, 10, 100]},
    X_train, y_train,
    scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error", "r2": "r2"},
    cv=None, task="regression",
)
```

## Clustering: `run_cluster_experiment`

```python
best_model, table = run_cluster_experiment(name, pipeline, param_grid, X,
                                           sample_size=None, random_state=42,
                                           out_dir="outputs", artifact_dir="artifacts")
```

- Clustering has no labels, so there is no cross-validation. The function fits the pipeline once for the baseline (the pipeline as given) and once for each setting in `param_grid`.
- The **last step of the pipeline must be the clusterer**, for example `("kmeans", KMeans(...))`. The scores are computed on the output of the steps before it, i.e. the preprocessed features the clusterer actually saw. Labels come from `labels_`, so KMeans, DBSCAN and AgglomerativeClustering all work.
- Each setting gets two scores:
  - **silhouette**: from -1 to 1, higher is better.
  - **Davies-Bouldin**: 0 or more, lower is better.
- The **best setting is the one with the highest silhouette**.
- `sample_size`: silhouette compares every pair of rows, which is slow on the full data. Pass `sample_size=10_000` there, as the Milestone 1 baseline did. The sample is drawn with `random_state`. Davies-Bouldin always uses all rows.
- A setting that produces fewer than 2 clusters gets `null` for both scores and cannot be chosen as best.
- DBSCAN noise points (label `-1`) are scored as one extra group.
- Returns the best fitted pipeline and a DataFrame with one row per setting, which is handy for an elbow or silhouette-vs-k plot.

```python
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from src.preprocessing.pipeline import get_pipeline_for_task
from src.tuning.cluster_experiment import run_cluster_experiment

pipe = Pipeline([("prep", get_pipeline_for_task("clustering")),
                 ("kmeans", KMeans(n_clusters=8, random_state=42))])
best, table = run_cluster_experiment("kmeans", pipe, {"kmeans__n_clusters": range(2, 11)},
                                     X_train, sample_size=10_000)
```

## Results CSV columns

| Column | Content |
|---|---|
| `task` | `regression`, `classification` or `clustering` |
| `model` | the `name` you passed |
| `config` | `baseline (untuned)`, or a description of the search. For example: `tuned (grid search, 4 candidates, refit on mae, 52.3s total)`. The time at the end is the total search time. |
| `cv_metrics` | JSON. **Supervised:** `{"<scorer name>": {"mean": ..., "std": ...}}` over the CV folds. **Clustering:** `{"n_clusters": ..., "silhouette": ..., "davies_bouldin": ...}` |
| `best_params` | JSON of the chosen hyperparameters. `{}` for the baseline means the pipeline's defaults. |
| `fit_time_s` | Seconds to fit that one configuration: the average per CV fold for supervised tasks, a single fit for clustering. This makes the cost of the baseline and tuned models comparable. |
| `timestamp` | When the row was written (local time, ISO format) |

**Metric signs.** Metric values are stored exactly as sklearn returns them, keyed by the
scorer name. sklearn makes "higher is always better", so error metrics are
**negative**. For example, `neg_mean_absolute_error = -15.76` means an MAE of 15.76 EUR.
Flip the sign when you write the report. The `std` is sklearn's: the spread
across folds, computed with `numpy.std`.

To read the results back:

```python
import json, pandas as pd
df = pd.read_csv("outputs/regression_results.csv")
df["cv_metrics"] = df["cv_metrics"].map(json.loads)
```

## Artifacts

The saved file is the whole fitted pipeline, preprocessing included:

```python
import joblib
model = joblib.load("artifacts/regression_ridge.joblib")
model.predict(X_new)   # raw feature columns in, predictions out
```

Running again with the same `task` and `name` **overwrites** the artifact, while the
CSV keeps every run. Use a new `name` if you want to keep both models.

## Rules

- Never pass the test split. Use it only once, in the final evaluation.
- Use `cv=None` unless you have a reason not to, so every model uses the same folds.
- The tests are in `tests/test_experiment.py`: `python -m pytest tests/test_experiment.py -q`
