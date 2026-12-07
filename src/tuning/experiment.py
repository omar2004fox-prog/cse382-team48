"""Shared tuning helper for the supervised tasks (regression, classification).

run_experiment() works on the TRAIN split only:
  1. baseline: cross-validate the pipeline exactly as given (untuned)
  2. tuned:    GridSearchCV or RandomizedSearchCV over param_grid
  3. append both rows to outputs/{task}_results.csv
  4. save the best fitted pipeline to artifacts/{task}_{name}.joblib
The test split is never passed in, so this helper cannot touch it.
Usage and CSV columns: docs/experiment_helper.md
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_validate

from src.data.split import get_cv_splitter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
COLUMNS = ["task", "model", "config", "cv_metrics", "best_params", "fit_time_s", "timestamp"]


def _to_json(obj) -> str:
    # numpy numbers -> plain Python numbers; anything else (e.g. an estimator) -> its text
    return json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def make_row(task, name, config, metrics, params, fit_time_s) -> dict:
    """One line of a results CSV (shared with cluster_experiment.py)."""
    return {
        "task": task,
        "model": name,
        "config": config,
        "cv_metrics": _to_json(metrics),
        "best_params": _to_json(params),
        "fit_time_s": round(float(fit_time_s), 4),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


def append_results(rows: list[dict], csv_path: Path) -> Path:
    """Append rows to a results CSV; write the header only when the file is new."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(
        csv_path, mode="a", header=not csv_path.exists(), index=False
    )
    return csv_path


def save_artifact(model, artifact_dir: Path, filename: str) -> Path:
    path = Path(artifact_dir) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def run_experiment(
    name,
    pipeline,
    param_grid,
    X_train,
    y_train,
    scoring,
    cv,
    task,
    search="grid",
    n_iter=None,
    random_state=42,
    out_dir=OUTPUTS_DIR,
    artifact_dir=ARTIFACTS_DIR,
):
    """Baseline CV + tuned search for one model; log both rows; return the best pipeline.

    scoring : a scorer name ("r2") or a dict {"name": scorer}. With a dict the
              search refits on the FIRST key (the primary metric).
    cv      : a splitter, or None to use the team splitter get_cv_splitter(task).
    search  : "grid" (GridSearchCV) or "random" (RandomizedSearchCV, n_iter draws, default 10).
    """
    # Always work with a dict of scorers so single- and multi-metric look the same.
    scorers = {scoring: scoring} if isinstance(scoring, str) else dict(scoring)
    primary = next(iter(scorers))
    if cv is None:
        cv = get_cv_splitter(task, random_state=random_state)

    # 1. Baseline: the untuned pipeline, same folds as the search below.
    #    (cross_validate fits copies, so `pipeline` itself stays unfitted.)
    res = cross_validate(pipeline, X_train, y_train, scoring=scorers, cv=cv)
    baseline_metrics = {
        m: {"mean": float(np.mean(res[f"test_{m}"])), "std": float(np.std(res[f"test_{m}"]))}
        for m in scorers
    }
    baseline = make_row(task, name, "baseline (untuned)", baseline_metrics, {},
                        np.mean(res["fit_time"]))

    # 2. Tuned: search over param_grid, refit the best config on all of X_train.
    if search == "grid":
        searcher = GridSearchCV(pipeline, param_grid, scoring=scorers, refit=primary, cv=cv)
    elif search == "random":
        searcher = RandomizedSearchCV(pipeline, param_grid, n_iter=n_iter or 10,
                                      scoring=scorers, refit=primary, cv=cv,
                                      random_state=random_state)
    else:
        raise ValueError(f"search must be 'grid' or 'random', got {search!r}")
    start = time.perf_counter()
    searcher.fit(X_train, y_train)
    search_s = time.perf_counter() - start

    best = searcher.best_index_
    cvr = searcher.cv_results_
    tuned_metrics = {
        m: {"mean": float(cvr[f"mean_test_{m}"][best]), "std": float(cvr[f"std_test_{m}"][best])}
        for m in scorers
    }
    n_candidates = len(cvr["params"])
    config = f"tuned ({search} search, {n_candidates} candidates, refit on {primary}, {search_s:.1f}s total)"
    tuned = make_row(task, name, config, tuned_metrics, searcher.best_params_,
                     cvr["mean_fit_time"][best])

    # 3-4. Log and save.
    append_results([baseline, tuned], Path(out_dir) / f"{task}_results.csv")
    path = save_artifact(searcher.best_estimator_, artifact_dir, f"{task}_{name}.joblib")
    print(f"[{task}/{name}] {primary}: baseline={baseline_metrics[primary]['mean']:.4f} "
          f"tuned={tuned_metrics[primary]['mean']:.4f}  best={searcher.best_params_}  -> {path}")
    return searcher.best_estimator_
