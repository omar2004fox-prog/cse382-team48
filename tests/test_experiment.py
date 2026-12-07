"""Tests for the shared tuning helpers, on tiny synthetic datasets (fast)."""

import json

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_classification, make_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.tuning.cluster_experiment import run_cluster_experiment
from src.tuning.experiment import COLUMNS, run_experiment


def read_results(path):
    df = pd.read_csv(path)
    assert list(df.columns) == COLUMNS
    return df


def test_regression_grid_single_metric(tmp_path):
    X, y = make_regression(n_samples=120, n_features=5, noise=10, random_state=0)
    pipe = Pipeline([("scale", StandardScaler()), ("model", Ridge())])

    best = run_experiment("ridge", pipe, {"model__alpha": [0.1, 1.0, 10.0]}, X, y,
                          scoring="neg_mean_absolute_error", cv=KFold(3), task="regression",
                          out_dir=tmp_path, artifact_dir=tmp_path)

    df = read_results(tmp_path / "regression_results.csv")
    assert len(df) == 2
    assert df["config"].iloc[0] == "baseline (untuned)"
    assert df["config"].iloc[1].startswith("tuned (grid search, 3 candidates")
    metrics = json.loads(df["cv_metrics"].iloc[1])
    assert metrics["neg_mean_absolute_error"]["mean"] < 0      # raw sklearn sign kept
    assert json.loads(df["best_params"].iloc[1])["model__alpha"] in [0.1, 1.0, 10.0]

    saved = joblib.load(tmp_path / "regression_ridge.joblib")
    assert (saved.predict(X[:5]) == best.predict(X[:5])).all()


def test_classification_random_multi_metric_appends(tmp_path):
    X, y = make_classification(n_samples=150, n_features=6, random_state=0)
    pipe = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression())])
    scoring = {"f1": "f1", "roc_auc": "roc_auc"}            # primary metric = first key

    for _ in range(2):                                     # second run must append, not overwrite
        run_experiment("logreg", pipe, {"model__C": [0.01, 0.1, 1, 10]}, X, y,
                       scoring=scoring, cv=None, task="classification",
                       search="random", n_iter=2, out_dir=tmp_path, artifact_dir=tmp_path)

    df = read_results(tmp_path / "classification_results.csv")
    assert len(df) == 4                                    # 2 runs x (baseline, tuned)
    assert "refit on f1" in df["config"].iloc[1]
    assert set(json.loads(df["cv_metrics"].iloc[1])) == {"f1", "roc_auc"}
    assert (tmp_path / "classification_logreg.joblib").exists()


def test_cluster_experiment_picks_best_k(tmp_path):
    X, _ = make_blobs(n_samples=200, centers=3, cluster_std=0.5, random_state=0)
    pipe = Pipeline([("scale", StandardScaler()),
                     ("kmeans", KMeans(n_clusters=8, n_init=10, random_state=0))])

    best, table = run_cluster_experiment("kmeans", pipe, {"kmeans__n_clusters": [2, 3, 4, 5]},
                                         X, sample_size=100,
                                         out_dir=tmp_path, artifact_dir=tmp_path)

    assert len(table) == 4
    assert best["kmeans"].n_clusters == 3                  # the true number of blobs
    df = read_results(tmp_path / "clustering_results.csv")
    assert len(df) == 2
    base = json.loads(df["cv_metrics"].iloc[0])
    tuned = json.loads(df["cv_metrics"].iloc[1])
    assert tuned["silhouette"] > base["silhouette"]
    assert tuned["davies_bouldin"] < base["davies_bouldin"]
    assert (tmp_path / "clustering_kmeans.joblib").exists()
