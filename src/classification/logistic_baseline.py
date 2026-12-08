"""Classification baseline for IsCanceled (Milestone 1): untuned logistic regression.

Steps:
  1. Clean the data, add team features, and make a stratified 80/20 split.
  2. Run five-fold stratified CV on the training split for the prior dummy and
     logistic regression, fitting the preprocessor within each fold.
  3. Use out-of-fold probabilities for the confusion matrix and curves.
  4. Compare feature sets on the same training rows and folds.
  5. Fit and save the logistic pipeline on all training rows.
  6. Keep the test split for Milestone 2 unless eval_test=True is passed.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

from src.data.split import get_cv_splitter, split_data
from src.features.engineering import add_features
from src.features.feature_sets import get_feature_lists
from src.preprocessing.cleaning import clean_common
from src.preprocessing.pipeline import build_preprocessor, get_pipeline_for_task


SEED = 42
N_FOLDS = 5
TASK = "classification"
THRESHOLD = 0.5
DUMMY_LABEL = "Prior dummy (reference)"
BASELINE_LABEL = "Logistic Regression (baseline)"
SPECIAL_REQUEST_FEATURES = {"TotalOfSpecialRequests", "HasSpecialRequests"}
CHECK_IN_NUMERIC = ("BookingChanges", "RequiredCarParkingSpaces")
CHECK_IN_CATEGORICAL = ("AssignedRoomType", "Country")
SCORING = {
    "Accuracy": "accuracy",
    "Precision": make_scorer(precision_score, zero_division=0),
    "Recall": "recall",
    "F1": "f1",
    "ROC-AUC": "roc_auc",
    "PR-AUC": "average_precision",
}


# ----------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------
def build_baseline_pipeline(model: str = "logistic", seed: int = SEED) -> Pipeline:
    """Team preprocessor and one untuned classifier in a single pipeline."""
    if model == "logistic":
        classifier = LogisticRegression(max_iter=2000, random_state=seed)
    elif model == "dummy":
        classifier = DummyClassifier(strategy="prior")
    else:
        raise ValueError(f"Unknown baseline model '{model}'. Use 'logistic' or 'dummy'.")
    return Pipeline([
        ("prep", get_pipeline_for_task(TASK)),
        ("model", classifier),
    ])


def classification_metrics(y_true, y_proba, threshold: float = THRESHOLD) -> dict[str, float]:
    """Score positive-class probabilities for IsCanceled=1 using a fixed threshold."""
    y_pred = np.asarray(y_proba) >= threshold
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_proba),
        "PR-AUC": average_precision_score(y_true, y_proba),
    }


def cross_validate_model(
    pipeline: Pipeline, X, y, n_folds: int = N_FOLDS, seed: int = SEED
) -> pd.DataFrame:
    """Return per-fold validation metrics and fit times."""
    cv = get_cv_splitter(TASK, n_splits=n_folds, random_state=seed)
    res = cross_validate(
        pipeline, X, y, cv=cv, scoring=SCORING, return_train_score=False,
        error_score="raise",
    )
    return pd.DataFrame({
        "fold": range(1, n_folds + 1),
        **{metric: res[f"test_{metric}"] for metric in SCORING},
        "fit_seconds": res["fit_time"],
    })


def summarize_cv(folds: pd.DataFrame) -> dict[str, float]:
    """Report mean and sample standard deviation across the validation folds."""
    scores = folds[list(SCORING)]
    return {
        **{f"CV_{metric}_mean": value for metric, value in scores.mean().items()},
        **{f"CV_{metric}_std": value for metric, value in scores.std().items()},
    }


def leakage_check(df, X_train, y_train, team_folds, seed: int = SEED) -> pd.DataFrame:
    """Compare feature sets with the same training rows, model and CV folds."""
    num_cols, cat_cols = get_feature_lists(TASK)
    without_requests = [column for column in num_cols if column not in SPECIAL_REQUEST_FEATURES]
    rows = [{"feature_set": "team (used)", **summarize_cv(team_folds)}]
    variants = [
        ("without special requests", without_requests, cat_cols),
        ("leaky", [*num_cols, *CHECK_IN_NUMERIC], [*cat_cols, *CHECK_IN_CATEGORICAL]),
    ]
    for label, numeric, categorical in variants:
        X = df.loc[X_train.index, numeric + categorical]
        pipeline = Pipeline([
            ("prep", build_preprocessor(numeric, categorical)),
            ("model", LogisticRegression(max_iter=2000, random_state=seed)),
        ])
        folds = cross_validate_model(pipeline, X, y_train, seed=seed)
        rows.append({"feature_set": label, **summarize_cv(folds)})
    return pd.DataFrame(rows)


def coefficient_table(fitted: Pipeline) -> pd.DataFrame:
    """Return cancellation log-odds coefficients sorted by absolute size."""
    names = fitted["prep"].get_feature_names_out()
    coefs = fitted["model"].coef_[0]
    table = pd.DataFrame({"feature": names, "coefficient": coefs})
    table["type"] = np.where(table["feature"].str.startswith("numeric__"), "numeric", "categorical")
    table["feature"] = table["feature"].str.replace(r"^(numeric|categorical)__", "", regex=True)
    order = table["coefficient"].abs().sort_values(ascending=False).index
    return table.loc[order].reset_index(drop=True)


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def plot_confusion_matrix(matrix: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(matrix, display_labels=["Kept", "Canceled"]).plot(
        ax=ax, cmap="Blues", values_format=",d", colorbar=False,
    )
    ax.set_title(f"Out-of-fold confusion matrix (threshold {THRESHOLD})")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_roc_pr_curves(y_true, y_proba, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    RocCurveDisplay.from_predictions(y_true, y_proba, name="Logistic Regression", ax=axes[0])
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Chance")
    axes[0].set_title("Out-of-fold ROC")
    PrecisionRecallDisplay.from_predictions(y_true, y_proba, name="Logistic Regression", ax=axes[1])
    prevalence = y_true.mean()
    axes[1].axhline(prevalence, linestyle="--", color="gray", label=f"Chance ({prevalence:.1%})")
    axes[1].set_title("Out-of-fold precision–recall")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_coefficients(coefs: pd.DataFrame, path: Path, top: int = 15) -> None:
    sub = coefs.head(top).iloc[::-1]
    colors = np.where(sub["coefficient"] >= 0, "seagreen", "indianred")
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.barh(sub["feature"], sub["coefficient"], color=colors)
    ax.axvline(0, color="gray", lw=1)
    ax.set_xlabel("Coefficient (change in cancellation log-odds)")
    ax.set_title(f"Logistic Regression: {len(sub)} largest coefficients")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------
def run(
    df_raw: pd.DataFrame,
    out_dir: Path = Path("outputs/classification"),
    artifact_dir: Path = Path("artifacts"),
    eval_test: bool = False,
    run_leakage_check: bool = True,
    test_size: float = 0.20,
    seed: int = SEED,
):
    df = clean_common(df_raw, verbose=False)
    n_clean = len(df)
    df = add_features(df)
    X_train, X_test, y_train, y_test = split_data(
        df, task=TASK, test_size=test_size, random_state=seed,
    )
    num_cols, cat_cols = get_feature_lists(TASK)
    print(f"Loaded: {len(df_raw):,}  Cleaned: {n_clean:,}  With engineered features: {len(df):,}")
    print(f"Train: {len(X_train):,}  Test: {len(X_test):,}  Train cancellation rate: {y_train.mean():.2%}")
    print(f"Features: {len(num_cols)} numeric + {len(cat_cols)} categorical")

    tables = Path(out_dir) / "tables"
    figures = Path(out_dir) / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    print(f"\n{N_FOLDS}-fold stratified cross-validation on the train split:")
    dummy = build_baseline_pipeline("dummy", seed=seed)
    model = build_baseline_pipeline("logistic", seed=seed)
    dummy_folds = cross_validate_model(dummy, X_train, y_train, seed=seed)
    team_folds = cross_validate_model(model, X_train, y_train, seed=seed)
    cv_tables, summary_rows = [], []
    for label, folds in [(DUMMY_LABEL, dummy_folds), (BASELINE_LABEL, team_folds)]:
        cv_tables.append(folds.assign(model=label)[["model", *folds.columns]])
        cv_metrics = summarize_cv(folds)
        summary_rows.append({
            "model": label,
            "configuration": "untuned",
            **cv_metrics,
            "fit_seconds_per_fold": folds["fit_seconds"].mean(),
        })
        scores = "  ".join(f"{metric}={cv_metrics[f'CV_{metric}_mean']:.4f}" for metric in SCORING)
        print(f"  {label}: {scores}")
    pd.concat(cv_tables, ignore_index=True).round(4).to_csv(tables / "cv_folds.csv", index=False)

    oof = cross_val_predict(
        model, X_train, y_train, method="predict_proba",
        cv=get_cv_splitter(TASK, n_splits=N_FOLDS, random_state=seed),
    )[:, 1]
    matrix = confusion_matrix(y_train, oof >= THRESHOLD, labels=[0, 1])
    pd.DataFrame(
        matrix, index=["actual_kept", "actual_canceled"],
        columns=["predicted_kept", "predicted_canceled"],
    ).to_csv(tables / "confusion_matrix_oof.csv", index_label="actual")
    plot_confusion_matrix(matrix, figures / "confusion_matrix.png")
    plot_roc_pr_curves(y_train, oof, figures / "roc_pr_curves.png")
    print(f"\nOut-of-fold confusion matrix (threshold {THRESHOLD}):")
    print(f"  TN={matrix[0, 0]:,}  FP={matrix[0, 1]:,}  FN={matrix[1, 0]:,}  TP={matrix[1, 1]:,}")

    if run_leakage_check:
        audit = leakage_check(df, X_train, y_train, team_folds, seed=seed)
        audit.round(4).to_csv(tables / "leakage_check.csv", index=False)
        print("\nLeakage sensitivity check (same training rows and CV folds):")
        print(audit[["feature_set", "CV_ROC-AUC_mean", "CV_PR-AUC_mean"]].round(4).to_string(index=False))

    model.fit(X_train, y_train)
    train_m = classification_metrics(y_train, model.predict_proba(X_train)[:, 1])
    summary_rows[1].update({f"train_{metric}": value for metric, value in train_m.items()})
    summary = pd.DataFrame(summary_rows)
    summary.round(4).to_csv(tables / "baseline_metrics.csv", index=False)
    scores = "  ".join(f"{metric}={value:.4f}" for metric, value in train_m.items())
    print(f"\nLogistic Regression fitted on all train rows: {scores}")

    coefs = coefficient_table(model)
    coefs.round(4).to_csv(tables / "coefficients.csv", index=False)
    plot_coefficients(coefs, figures / "coefficients.png")
    print("\nLargest coefficients:")
    print(coefs.head(8).round(4).to_string(index=False))

    if eval_test:
        test_m = classification_metrics(y_test, model.predict_proba(X_test)[:, 1])
        scores = "  ".join(f"{metric}={value:.4f}" for metric, value in test_m.items())
        print(f"\nTEST (single evaluation): {scores}")
        pd.DataFrame([{"model": BASELINE_LABEL, "split": "test", **test_m}]).round(4).to_csv(
            tables / "test_metrics.csv", index=False,
        )
    else:
        print("\nTest split not evaluated (reserved for Milestone 2).")

    artifact_path = Path(artifact_dir) / "logistic_regression_baseline.pkl"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    with artifact_path.open("wb") as f:
        pickle.dump(model, f)
    print(f"\nSaved model -> {artifact_path}")
    print(f"Saved tables and figures -> {out_dir}")
    return summary, coefs


if __name__ == "__main__":
    from src.data.loader import load

    run(load())
