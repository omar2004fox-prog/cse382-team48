"""Shared tuning helper for clustering (no labels, so no cross-validation).

run_cluster_experiment() fits the pipeline once per parameter setting and
scores the clusters with two label-free metrics:
  * silhouette     (-1..1, higher is better)  - optionally on a random sample
  * Davies-Bouldin (>= 0, lower is better)
The scores are computed on the PREPROCESSED features (what the clusterer saw).
The best setting is the one with the highest silhouette. Baseline + best rows go
to outputs/clustering_results.csv, the best pipeline to artifacts/clustering_{name}.joblib.
Usage and CSV columns: docs/experiment_helper.md
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import ParameterGrid

from src.tuning.experiment import ARTIFACTS_DIR, OUTPUTS_DIR, append_results, make_row, save_artifact

TASK = "clustering"


def cluster_scores(X_prep, labels, sample_size=None, random_state=42) -> dict:
    """Silhouette and Davies-Bouldin, or None for both if there is only one cluster."""
    n_labels = len(np.unique(labels))
    result = {"n_clusters": n_labels, "silhouette": None, "davies_bouldin": None}
    if not 2 <= n_labels < len(labels):    # both scores are undefined here
        return result
    if sample_size is not None:
        sample_size = min(sample_size, len(labels))
    result["silhouette"] = float(silhouette_score(
        X_prep, labels, sample_size=sample_size, random_state=random_state))
    result["davies_bouldin"] = float(davies_bouldin_score(X_prep, labels))
    return result


def fit_and_score(pipeline, params, X, sample_size=None, random_state=42):
    """Fit a copy of `pipeline` with `params`; return (fitted model, scores, fit seconds)."""
    model = clone(pipeline).set_params(**params)
    start = time.perf_counter()
    model.fit(X)
    seconds = time.perf_counter() - start
    # model[:-1] = every step except the clusterer, i.e. the preprocessing
    X_prep = model[:-1].transform(X) if len(model) > 1 else X
    labels = model[-1].labels_         # works for KMeans, DBSCAN, Agglomerative, ...
    return model, cluster_scores(X_prep, labels, sample_size, random_state), seconds


def run_cluster_experiment(
    name,
    pipeline,
    param_grid,
    X,
    sample_size=None,
    random_state=42,
    out_dir=OUTPUTS_DIR,
    artifact_dir=ARTIFACTS_DIR,
):
    """Score the untuned pipeline and every setting in param_grid; log baseline + best.

    pipeline    : sklearn Pipeline whose LAST step is the clusterer (e.g. "kmeans").
    param_grid  : dict (or list of dicts) as for GridSearchCV, e.g. {"kmeans__n_clusters": [2, 3, 4]}.
    sample_size : rows used for silhouette (None = all rows; use ~10_000 on the full data).
    Returns (best fitted pipeline, DataFrame with one row per setting).
    """
    _, base_scores, base_s = fit_and_score(pipeline, {}, X, sample_size, random_state)
    baseline = make_row(TASK, name, "baseline (untuned)", base_scores, {}, base_s)

    start = time.perf_counter()
    rows, best = [], None             # best = (silhouette, model, params, scores, seconds)
    for params in ParameterGrid(param_grid):
        model, scores, seconds = fit_and_score(pipeline, params, X, sample_size, random_state)
        rows.append({**params, **scores, "fit_time_s": seconds})
        sil = scores["silhouette"]
        if sil is not None and (best is None or sil > best[0]):
            best = (sil, model, params, scores, seconds)
    total_s = time.perf_counter() - start
    if best is None:
        raise ValueError("No setting produced 2 or more clusters, so nothing could be scored.")

    _, best_model, best_params, best_scores, best_s = best
    config = f"tuned (grid of {len(rows)} settings, best by silhouette, {total_s:.1f}s total)"
    tuned = make_row(TASK, name, config, best_scores, best_params, best_s)

    append_results([baseline, tuned], Path(out_dir) / f"{TASK}_results.csv")
    path = save_artifact(best_model, artifact_dir, f"{TASK}_{name}.joblib")
    print(f"[{TASK}/{name}] silhouette: baseline={base_scores['silhouette']} "
          f"tuned={best_scores['silhouette']:.4f}  best={best_params}  -> {path}")
    return best_model, pd.DataFrame(rows)
