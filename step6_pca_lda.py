"""Step 6: PCA and LDA.

1. How much variance each principal component explains, and how many we keep (95% rule).
2. Two regression models and two classification models with and without PCA.
3. For classification also with LDA (original vs PCA vs LDA).
PCA and LDA sit INSIDE the pipeline, so they are fitted on the training folds only.

Reads:  data/train.csv (the test set is NOT used here)
Writes: outputs/pca_lda/ and the fitted PCA/LDA pipelines in models/
Run alone with: python step6_pca_lda.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier, XGBRegressor

import helpers

OUT = "outputs/pca_lda/"
REGRESSION_SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error",
                      "r2": "r2"}
CLASSIFICATION_SCORING = {"pr_auc": "average_precision", "roc_auc": "roc_auc", "f1": "f1"}


# Fit the preprocessing + a full PCA on the training rows and return the explained
# variance of each component, plus k = the fewest components that reach the target (95%)
def explained_variance(X, target):
    prepared = helpers.build_preprocessor().fit_transform(X)
    pca = PCA(random_state=42).fit(prepared)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    k = int(np.argmax(cumulative >= target)) + 1
    table = pd.DataFrame({"component": range(1, len(cumulative) + 1),
                          "variance": pca.explained_variance_ratio_.round(4),
                          "cumulative": cumulative.round(4)})
    return table, k, prepared.shape[1]


# Figure: cumulative explained variance with the chosen k marked
def plot_variance(table, k, task):
    plt.figure(figsize=(7, 4))
    plt.plot(table["component"], table["cumulative"], marker=".")
    plt.axhline(0.95, color="gray", linestyle="--")
    plt.axvline(k, color="red", linestyle="--", label="k = " + str(k))
    plt.xlabel("number of components")
    plt.ylabel("cumulative explained variance")
    plt.title("PCA explained variance (" + task + ")")
    plt.legend()
    plt.tight_layout()
    plt.savefig(helpers.full_path(OUT + "explained_variance_" + task + ".png"), dpi=110)
    plt.close()


# Build a pipeline: preprocessing -> (PCA or LDA or nothing) -> model
def build(model, reduction):
    steps = [("prep", helpers.build_preprocessor())]
    if reduction is not None:
        steps.append(("reduce", reduction))
    steps.append(("model", model))
    return Pipeline(steps)


# Cross-validate every (model, features) combination with the same folds
def compare(combinations, X, y, groups, scoring, task, config):
    rows = []
    for model_name, features_name, pipeline in combinations:
        print("  ", task, model_name, features_name)
        row = {"task": task, "model": model_name, "features": features_name}
        row.update(helpers.cross_validate_baseline(pipeline, X, y, groups, scoring, config))
        rows.append(row)
    return rows


# Explained variance and the number of components for both tasks; saved to chosen_k.json
def choose_components(train, reg, config):
    chosen_k = {}
    for task, data in [("regression", reg), ("classification", train)]:
        table, k, n_columns = explained_variance(helpers.get_features(data), config["pca_variance"])
        table.to_csv(helpers.full_path(OUT + "explained_variance_" + task + ".csv"), index=False)
        plot_variance(table, k, task)
        chosen_k[task] = {"k": k, "columns_before_pca": n_columns,
                          "variance_kept": float(table["cumulative"][k - 1])}
    helpers.save_json(chosen_k, OUT + "chosen_k.json")
    return chosen_k


# Regression: Linear Regression and XGBoost, original features vs PCA
def regression_combinations(k):
    return [
        ("Linear Regression", "original", build(LinearRegression(), None)),
        ("Linear Regression", "PCA", build(LinearRegression(), PCA(n_components=k, random_state=42))),
        ("XGBoost", "original", build(XGBRegressor(random_state=42, n_jobs=-1), None)),
        ("XGBoost", "PCA", build(XGBRegressor(random_state=42, n_jobs=-1),
                                 PCA(n_components=k, random_state=42))),
    ]


# Classification: Logistic Regression and XGBoost, original vs PCA vs LDA
# (LDA with two classes gives at most 1 component)
def classification_combinations(k):
    combinations = []
    for model_name in ["Logistic Regression", "XGBoost"]:
        for features_name in ["original", "PCA", "LDA"]:
            model = LogisticRegression(max_iter=2000)
            if model_name == "XGBoost":
                model = XGBClassifier(random_state=42, n_jobs=-1)
            reduction = None
            if features_name == "PCA":
                reduction = PCA(n_components=k, random_state=42)
            if features_name == "LDA":
                reduction = LinearDiscriminantAnalysis(n_components=1)
            combinations.append((model_name, features_name, build(model, reduction)))
    return combinations


# Save fitted PCA and LDA pipelines (trained on the training rows) as artifacts
def save_reduction_pipelines(train, k):
    X = helpers.get_features(train)
    pca_pipeline = build(LogisticRegression(max_iter=2000), PCA(n_components=k, random_state=42))
    joblib.dump(pca_pipeline.fit(X, train["IsCanceled"]), helpers.full_path("models/logistic_pca.joblib"))
    lda_pipeline = build(LogisticRegression(max_iter=2000), LinearDiscriminantAnalysis(n_components=1))
    joblib.dump(lda_pipeline.fit(X, train["IsCanceled"]), helpers.full_path("models/logistic_lda.joblib"))


def main():
    config = helpers.load_config()
    helpers.make_folder(OUT)
    train, test = helpers.load_train_test(config)
    reg = helpers.regression_rows(train)
    chosen_k = choose_components(train, reg, config)

    # Cross-validate every combination with the same grouped folds as step3/step4
    rows = compare(regression_combinations(chosen_k["regression"]["k"]), helpers.get_features(reg),
                   reg["ADR"], reg["group"], REGRESSION_SCORING, "regression", config)
    rows = rows + compare(classification_combinations(chosen_k["classification"]["k"]),
                          helpers.get_features(train), train["IsCanceled"], train["group"],
                          CLASSIFICATION_SCORING, "classification", config)
    table = pd.DataFrame(rows)
    table.to_csv(helpers.full_path(OUT + "comparison.csv"), index=False)
    save_reduction_pipelines(train, chosen_k["classification"]["k"])
    print(table.to_string(index=False))
    print("Step 6 done: results in outputs/pca_lda/")

if __name__ == "__main__":
    main()
