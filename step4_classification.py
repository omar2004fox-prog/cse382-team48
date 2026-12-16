"""Step 4: predict IsCanceled (classification). Compare 3 models, baseline and tuned,
then choose the decision threshold on out-of-fold probabilities of the TRAINING data.

Reads:  data/train.csv (the test set is NOT used here)
Writes: models/classification_model.joblib, outputs/classification/, the threshold in config.yaml
Run alone with: python step4_classification.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_curve)
from sklearn.model_selection import cross_val_predict
from xgboost import XGBClassifier

import helpers

OUT = "outputs/classification/"

# The scores we record. PR-AUC (the first one) chooses the model, because only 31% of
# bookings are canceled and PR-AUC focuses on how well we find that smaller class.
SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
}


# The three models with default settings (the baselines)
def baseline_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Random Forest": RandomForestClassifier(random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(random_state=42, n_jobs=-1),
    }


# The models to tune and their small grids (a few values per setting)
def tuning_grids():
    return {
        "Logistic Regression": (LogisticRegression(max_iter=2000),
                                {"model__C": [0.01, 0.1, 1, 10],
                                 "model__class_weight": [None, "balanced"]}),
        "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
                          {"model__max_depth": [10, 20],
                           "model__min_samples_leaf": [2, 5],
                           "model__class_weight": [None, "balanced"]}),
        "XGBoost": (XGBClassifier(n_estimators=300, random_state=42, n_jobs=-1),
                    {"model__learning_rate": [0.05, 0.1],
                     "model__max_depth": [6, 8],
                     "model__scale_pos_weight": [1, 2]}),
    }


# Cross-validate the reference (always predicts the most common class) and the baselines
def run_baselines(X, y, groups, config):
    rows = []
    reference = helpers.make_pipeline(DummyClassifier(strategy="prior"))
    row = {"model": "Prior predictor (reference)", "config": "reference"}
    row.update(helpers.cross_validate_baseline(reference, X, y, groups, SCORING, config))
    rows.append(row)
    models = baseline_models()
    for name in models:
        print("  baseline:", name)
        row = {"model": name, "config": "baseline"}
        row.update(helpers.cross_validate_baseline(helpers.make_pipeline(models[name]), X, y,
                                                   groups, SCORING, config))
        rows.append(row)
    return rows


# Grid-search each model; keep the fitted searches so the winner can be saved
def run_tuning(X, y, groups, config):
    rows = []
    searches = {}
    grids = tuning_grids()
    for name in grids:
        print("  tuning:", name)
        model, grid = grids[name]
        search, scores = helpers.grid_search(helpers.make_pipeline(model), grid, X, y, groups,
                                             SCORING, "pr_auc", config)
        searches[name] = search
        row = {"model": name, "config": "tuned"}
        row.update(scores)
        row["best_params"] = str(search.best_params_)
        rows.append(row)
        file_name = OUT + "tuning_" + name.replace(" ", "_").lower() + ".csv"
        pd.DataFrame(search.cv_results_).to_csv(helpers.full_path(file_name), index=False)
    return rows, searches


# Pick the row with the highest CV PR-AUC (reference excluded) and return a fitted pipeline
def choose_and_fit(table, searches, X, y):
    candidates = table[table["config"] != "reference"]
    best = candidates.sort_values("pr_auc", ascending=False).iloc[0]
    if best["config"] == "tuned":
        pipeline = searches[best["model"]].best_estimator_
    else:
        pipeline = helpers.make_pipeline(baseline_models()[best["model"]])
        pipeline.fit(X, y)
    return best, pipeline


# Try thresholds 0.10, 0.11, ..., 0.90 on the out-of-fold probabilities and
# record precision, recall and F1 of the "canceled" class for each one
def threshold_table(y, probabilities):
    rows = []
    for i in range(10, 91):
        threshold = i / 100
        predicted = (probabilities >= threshold).astype(int)
        rows.append({"threshold": threshold,
                     "precision": round(precision_score(y, predicted, zero_division=0), 4),
                     "recall": round(recall_score(y, predicted), 4),
                     "f1": round(f1_score(y, predicted), 4)})
    return pd.DataFrame(rows)


# Write the chosen threshold into config.yaml by replacing the "threshold:" line,
# so the comments in config.yaml stay as they are
def write_threshold_to_config(threshold):
    path = helpers.full_path("config.yaml")
    with open(path, encoding="utf-8") as file:
        lines = file.readlines()
    for i in range(len(lines)):
        if lines[i].startswith("threshold:"):
            lines[i] = "threshold: " + str(threshold) + "\n"
    with open(path, "w", encoding="utf-8") as file:
        file.writelines(lines)


# Save the out-of-fold confusion matrices (threshold 0.5 and the chosen one) as a table
def save_confusion_matrices(y, probabilities, threshold):
    rows = []
    for t in [0.5, threshold]:
        tn, fp, fn, tp = confusion_matrix(y, (probabilities >= t).astype(int)).ravel()
        rows.append({"threshold": t, "TN": tn, "FP": fp, "FN": fn, "TP": tp})
    table = pd.DataFrame(rows)
    table.to_csv(helpers.full_path(OUT + "oof_confusion_matrices.csv"), index=False)
    return table


# Figure: F1, precision and recall for every threshold, with the chosen one marked
def plot_threshold(table, threshold):
    plt.figure(figsize=(7, 4))
    plt.plot(table["threshold"], table["f1"], label="F1")
    plt.plot(table["threshold"], table["precision"], label="precision")
    plt.plot(table["threshold"], table["recall"], label="recall")
    plt.axvline(threshold, color="black", linestyle="--", label="chosen " + str(threshold))
    plt.xlabel("threshold")
    plt.legend()
    plt.title("Out-of-fold scores on the training data")
    plt.tight_layout()
    plt.savefig(helpers.full_path(OUT + "threshold_search.png"), dpi=110)
    plt.close()


# Figure: out-of-fold ROC curve and precision-recall curve of the chosen model
def plot_roc_pr(y, probabilities):
    fpr, tpr, unused = roc_curve(y, probabilities)
    precision, recall, unused = precision_recall_curve(y, probabilities)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fpr, tpr)
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[0].set_title("ROC curve (out-of-fold)")
    axes[0].set_xlabel("false positive rate")
    axes[0].set_ylabel("true positive rate")
    axes[1].plot(recall, precision)
    axes[1].set_title("Precision-recall curve (out-of-fold)")
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    plt.tight_layout()
    plt.savefig(helpers.full_path(OUT + "oof_roc_pr.png"), dpi=110)
    plt.close()


# Threshold: out-of-fold probabilities on the training data (each row is predicted by a
# model that did not see it), then the threshold with the best F1. Written to config.yaml.
def choose_threshold(pipeline, X, y, groups, config):
    probabilities = cross_val_predict(pipeline, X, y, groups=groups, cv=helpers.make_cv(config),
                                      method="predict_proba")[:, 1]
    thresholds = threshold_table(y, probabilities)
    thresholds.to_csv(helpers.full_path(OUT + "threshold_search.csv"), index=False)
    best_row = thresholds.loc[thresholds["f1"].idxmax()]   # first (lowest) threshold with the best F1
    write_threshold_to_config(float(best_row["threshold"]))
    plot_threshold(thresholds, float(best_row["threshold"]))
    return best_row, probabilities


# Save which model and threshold were chosen, with their CV scores (read by step7, step8, app)
def save_summary(best, best_row, train_rows):
    helpers.save_json({"model": best["model"], "config": best["config"],
                       "cv_pr_auc": float(best["pr_auc"]), "cv_roc_auc": float(best["roc_auc"]),
                       "rule": "highest mean CV PR-AUC", "threshold": float(best_row["threshold"]),
                       "oof_f1_at_threshold": float(best_row["f1"]),
                       "oof_precision_at_threshold": float(best_row["precision"]),
                       "oof_recall_at_threshold": float(best_row["recall"]),
                       "train_rows": train_rows, "features": helpers.FEATURES},
                      OUT + "selected_model.json")


def main():
    config = helpers.load_config()
    helpers.make_folder(OUT)
    helpers.make_folder("models")

    # Training rows only. The inputs do NOT include ADR (see DECISIONS.md)
    train, test = helpers.load_train_test(config)
    X = helpers.get_features(train)
    y = train["IsCanceled"]
    groups = train["group"]

    # Compare baselines and tuned models with the same folds
    rows = run_baselines(X, y, groups, config)
    tuned_rows, searches = run_tuning(X, y, groups, config)
    table = pd.DataFrame(rows + tuned_rows)
    table.to_csv(helpers.full_path(OUT + "comparison.csv"), index=False)

    # Choose the model with the highest CV PR-AUC and save it
    best, pipeline = choose_and_fit(table, searches, X, y)
    joblib.dump(pipeline, helpers.full_path("models/classification_model.joblib"))

    # Choose the threshold on the training data and save the evidence
    best_row, probabilities = choose_threshold(pipeline, X, y, groups, config)
    threshold = float(best_row["threshold"])
    save_confusion_matrices(y, probabilities, threshold)
    plot_roc_pr(y, probabilities)
    save_summary(best, best_row, len(train))
    print(table[["model", "config", "pr_auc", "roc_auc", "f1", "fit_seconds_per_fold"]].to_string(index=False))
    print("Step 4 done. Chosen:", best["model"], best["config"], "- threshold", threshold)


if __name__ == "__main__":
    main()
