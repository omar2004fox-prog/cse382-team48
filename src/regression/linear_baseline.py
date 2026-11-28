"""Regression baseline for ADR (Milestone 1): Linear Regression, untuned.

Steps:
  1. clean the data and add the engineered features (same as the other tasks)
  2. keep only the regression feature set (no outcome / check-in columns)
  3. split 80/20 with the team split; the test rows are NOT used here
  4. 5-fold cross-validation on the train split for two untuned models:
       * DummyRegressor (always predicts the train mean)  -> the floor to beat
       * LinearRegression                                 -> the baseline model
     The preprocessor sits inside the sklearn Pipeline, so it is re-fitted on
     the training part of every fold (no leakage between folds).
  5. fit the baseline on the full train split, save tables, plots and the pipeline
  6. optional: ``eval_test=True`` scores the untouched test split ONE time.
     It is off by default because the test set is reserved for the final
     evaluation in Milestone 2.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

from src.data.split import get_cv_splitter, split_data
from src.features.engineering import add_features
from src.features.feature_sets import get_feature_lists
from src.preprocessing.cleaning import clean_common, clean_for_regression
from src.preprocessing.pipeline import get_pipeline_for_task

SEED = 42
N_FOLDS = 5
TASK = "regression"


# ----------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------
def build_baseline_pipeline(model: str = "linear") -> Pipeline:
    """Team preprocessor + one untuned regressor in a single sklearn Pipeline.

    ``model`` is ``"linear"`` (the baseline) or ``"dummy"`` (predicts the mean).
    Keeping both steps in one object means new bookings always get exactly the
    same preprocessing at inference time.
    """
    if model == "linear":
        regressor = LinearRegression()
    elif model == "dummy":
        regressor = DummyRegressor(strategy="mean")
    else:
        raise ValueError(f"Unknown baseline model '{model}'. Use 'linear' or 'dummy'.")
    return Pipeline([
        ("prep", get_pipeline_for_task(TASK)),
        ("model", regressor),
    ])


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE, MSE, RMSE and R2 (the metrics required by the project spec)."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
    }


def cross_validate_model(pipeline: Pipeline, X, y, n_folds: int = N_FOLDS) -> pd.DataFrame:
    """Per-fold validation scores (the model is trained on the other folds)."""
    cv = get_cv_splitter(TASK, n_splits=n_folds, random_state=SEED)
    res = cross_validate(
        pipeline, X, y, cv=cv,
        scoring={
            "MAE": "neg_mean_absolute_error",
            "MSE": "neg_mean_squared_error",
            "R2": "r2",
        },
        return_train_score=False,
    )
    folds = pd.DataFrame({
        "fold": range(1, n_folds + 1),
        "MAE": -res["test_MAE"],
        "MSE": -res["test_MSE"],
        "R2": res["test_R2"],
        "fit_seconds": res["fit_time"],
    })
    folds["RMSE"] = np.sqrt(folds["MSE"])
    return folds[["fold", "MAE", "MSE", "RMSE", "R2", "fit_seconds"]]


def coefficient_table(fitted: Pipeline) -> pd.DataFrame:
    """Linear coefficients with their feature names, sorted by absolute size.

    Numeric inputs are standardized, so their coefficients are comparable
    ("EUR change in ADR per 1 standard deviation"). One-hot columns are
    comparable only with each other (shift relative to the other categories).
    """
    names = fitted["prep"].get_feature_names_out()
    coefs = fitted["model"].coef_
    table = pd.DataFrame({"feature": names, "coefficient": coefs})
    table["type"] = np.where(table["feature"].str.startswith("numeric__"), "numeric", "categorical")
    table["feature"] = table["feature"].str.replace(r"^(numeric|categorical)__", "", regex=True)
    order = table["coefficient"].abs().sort_values(ascending=False).index
    return table.loc[order].reset_index(drop=True)


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def plot_pred_vs_actual(y_true, y_pred, path, n_points: int = 6000) -> None:
    idx = pd.Series(range(len(y_true))).sample(min(n_points, len(y_true)), random_state=SEED)
    yt, yp = np.asarray(y_true)[idx], np.asarray(y_pred)[idx]
    lim = [0, max(yt.max(), yp.max()) * 1.02]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(yt, yp, s=6, alpha=0.35)
    ax.plot(lim, lim, color="red", lw=1, label="perfect prediction")
    ax.set_xlim(lim)
    ax.set_ylim(min(0, yp.min()), lim[1])
    ax.set_xlabel("Actual ADR (EUR)")
    ax.set_ylabel("Predicted ADR (EUR, out-of-fold)")
    ax.set_title("Linear Regression baseline: predicted vs actual")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_residuals(y_true, y_pred, path) -> None:
    resid = np.asarray(y_true) - np.asarray(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(resid, bins=60, color="steelblue", edgecolor="white")
    axes[0].axvline(0, color="red", lw=1)
    axes[0].set_title("Residuals (actual - predicted)")
    axes[0].set_xlabel("Error (EUR)")
    sample = pd.Series(range(len(resid))).sample(min(6000, len(resid)), random_state=SEED)
    axes[1].scatter(np.asarray(y_pred)[sample], resid[sample], s=6, alpha=0.35)
    axes[1].axhline(0, color="red", lw=1)
    axes[1].set_title("Residuals vs predicted value")
    axes[1].set_xlabel("Predicted ADR (EUR)")
    axes[1].set_ylabel("Error (EUR)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_coefficients(coefs: pd.DataFrame, path, top: int = 15) -> None:
    sub = coefs.head(top).iloc[::-1]
    colors = np.where(sub["coefficient"] >= 0, "seagreen", "indianred")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(sub["feature"], sub["coefficient"], color=colors)
    ax.set_xlabel("Coefficient (EUR of ADR)")
    ax.set_title(f"Linear Regression: {top} largest coefficients")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------
def run(
    df_raw: pd.DataFrame,
    out_dir: Path = Path("outputs/regression"),
    artifact_dir: Path = Path("artifacts"),
    eval_test: bool = False,
    test_size: float = 0.20,
    seed: int = SEED,
):
    tables = Path(out_dir) / "tables"
    figures = Path(out_dir) / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    # 1. same cleaning + features as `main.py preprocess --task regression`
    df = clean_common(df_raw, verbose=False)
    df = clean_for_regression(df, verbose=False)
    df = add_features(df)

    # 2-3. split with the team function (regression feature set only)
    X_train, X_test, y_train, y_test = split_data(
        df, task=TASK, test_size=test_size, random_state=seed
    )
    num_cols, cat_cols = get_feature_lists(TASK)
    print(f"Rows after cleaning: {len(df):,}  Train: {len(X_train):,}  Test: {len(X_test):,} (not used)")
    print(f"Features: {len(num_cols)} numeric + {len(cat_cols)} categorical")

    # 4. cross-validation on the train split only
    print(f"\n{N_FOLDS}-fold cross-validation on the train split:")
    cv_tables, summary_rows = [], []
    for key, label in [("dummy", "Mean predictor (reference)"), ("linear", "Linear Regression (baseline)")]:
        folds = cross_validate_model(build_baseline_pipeline(key), X_train, y_train)
        folds.insert(0, "model", label)
        cv_tables.append(folds)
        mean, std = folds[["MAE", "MSE", "RMSE", "R2"]].mean(), folds[["MAE", "MSE", "RMSE", "R2"]].std()
        summary_rows.append({
            "model": label,
            "configuration": "untuned (default parameters)",
            **{f"CV_{m}_mean": mean[m] for m in mean.index},
            **{f"CV_{m}_std": std[m] for m in std.index},
            "fit_seconds_per_fold": folds["fit_seconds"].mean(),
        })
        print(f"  {label:<30} MAE={mean['MAE']:.2f}  RMSE={mean['RMSE']:.2f}  R2={mean['R2']:.3f}")
    pd.concat(cv_tables).round(4).to_csv(tables / "cv_folds.csv", index=False)

    # 5. fit the baseline on the full train split
    model = build_baseline_pipeline("linear").fit(X_train, y_train)
    train_m = regression_metrics(y_train, model.predict(X_train))
    summary = pd.DataFrame(summary_rows)
    summary.loc[summary["model"].str.startswith("Linear"), [f"train_{m}" for m in train_m]] = list(train_m.values())
    print(f"\nLinear Regression fitted on all train rows: "
          f"train MAE={train_m['MAE']:.2f}  RMSE={train_m['RMSE']:.2f}  R2={train_m['R2']:.3f}")

    # out-of-fold predictions for the diagnostic plots (still train data only)
    oof = cross_val_predict(
        build_baseline_pipeline("linear"), X_train, y_train,
        cv=get_cv_splitter(TASK, n_splits=N_FOLDS, random_state=seed),
    )
    plot_pred_vs_actual(y_train, oof, figures / "pred_vs_actual.png")
    plot_residuals(y_train, oof, figures / "residuals.png")

    coefs = coefficient_table(model)
    coefs.round(4).to_csv(tables / "coefficients.csv", index=False)
    plot_coefficients(coefs, figures / "coefficients.png")
    print("\nLargest coefficients:")
    print(coefs.head(8).round(2).to_string(index=False))

    # 6. optional single look at the test split
    if eval_test:
        test_m = regression_metrics(y_test, model.predict(X_test))
        print(f"\nTEST (single evaluation): MAE={test_m['MAE']:.2f}  RMSE={test_m['RMSE']:.2f}  R2={test_m['R2']:.3f}")
        pd.DataFrame([{"model": "Linear Regression (baseline)", "split": "test", **test_m}]) \
            .round(4).to_csv(tables / "test_metrics.csv", index=False)
    else:
        print("\nTest split not evaluated (reserved for the final evaluation in Milestone 2).")

    summary.round(4).to_csv(tables / "baseline_metrics.csv", index=False)

    # save the fitted pipeline so it can be reused without retraining
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    with open(artifact_dir / "linear_regression_baseline.pkl", "wb") as f:
        pickle.dump(model, f)
    print(f"\nSaved model -> {artifact_dir / 'linear_regression_baseline.pkl'}")
    print(f"Saved tables and figures -> {out_dir}")
    return summary, coefs
