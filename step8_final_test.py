"""Step 8: score the chosen models on the test set ONCE.

Everything was chosen before this step (models in step3/step4, threshold in step4),
using the training data only. This step only measures. If the results already exist,
it stops, so the test set is not looked at again and again.

Reads:  data/test.csv, models/regression_model.joblib, models/classification_model.joblib
Writes: outputs/final/ (test_regression.csv, test_classification.csv, figures)
Run alone with: python step8_final_test.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)

import helpers

OUT = "outputs/final/"


# Regression scores of the chosen ADR model on the test rows with a valid ADR
def test_regression(test, config):
    rows = helpers.regression_rows(test)
    model = joblib.load(helpers.full_path("models/regression_model.joblib"))
    predicted = model.predict(helpers.get_features(rows))
    mse = mean_squared_error(rows["ADR"], predicted)
    chosen = helpers.load_json("outputs/regression/selected_model.json")
    table = pd.DataFrame([{"model": chosen["model"] + " (" + chosen["config"] + ")",
                           "test_rows": len(rows),
                           "mae": round(float(mean_absolute_error(rows["ADR"], predicted)), 4),
                           "mse": round(float(mse), 4),
                           "rmse": round(float(np.sqrt(mse)), 4),
                           "r2": round(float(r2_score(rows["ADR"], predicted)), 4),
                           "cv_rmse": chosen["cv_rmse"]}])
    return table, rows["ADR"], predicted


# Classification scores of the chosen model, at the chosen threshold and at 0.5
def test_classification(test, config):
    model = joblib.load(helpers.full_path("models/classification_model.joblib"))
    y = test["IsCanceled"]
    probabilities = model.predict_proba(helpers.get_features(test))[:, 1]
    chosen = helpers.load_json("outputs/classification/selected_model.json")
    rows = []
    for threshold in [config["threshold"], 0.5]:
        predicted = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, predicted).ravel()
        rows.append({"model": chosen["model"] + " (" + chosen["config"] + ")",
                     "threshold": threshold, "test_rows": len(test),
                     "pr_auc": round(float(average_precision_score(y, probabilities)), 4),
                     "roc_auc": round(float(roc_auc_score(y, probabilities)), 4),
                     "accuracy": round(float(accuracy_score(y, predicted)), 4),
                     "precision": round(float(precision_score(y, predicted)), 4),
                     "recall": round(float(recall_score(y, predicted)), 4),
                     "f1": round(float(f1_score(y, predicted)), 4),
                     "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                     "cv_pr_auc": chosen["cv_pr_auc"]})
    return pd.DataFrame(rows)


# Figure: predicted vs actual ADR on the test set
def plot_regression(actual, predicted):
    plt.figure(figsize=(5, 5))
    plt.scatter(actual, predicted, s=3, alpha=0.3)
    plt.plot([0, 400], [0, 400], color="red")
    plt.xlabel("actual ADR")
    plt.ylabel("predicted ADR")
    plt.title("Test set: predicted vs actual ADR")
    plt.tight_layout()
    plt.savefig(helpers.full_path(OUT + "test_predicted_vs_actual.png"), dpi=110)
    plt.close()


# Figure: confusion matrix on the test set at the chosen threshold
def plot_confusion(row):
    matrix = [[row["TN"], row["FP"]], [row["FN"], row["TP"]]]
    plt.figure(figsize=(4, 4))
    plt.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(matrix[i][j]), ha="center", va="center")
    plt.xticks([0, 1], ["predicted 0", "predicted 1"])
    plt.yticks([0, 1], ["actual 0", "actual 1"])
    plt.title("Test confusion matrix (threshold " + str(row["threshold"]) + ")")
    plt.tight_layout()
    plt.savefig(helpers.full_path(OUT + "test_confusion_matrix.png"), dpi=110)
    plt.close()


def main():
    config = helpers.load_config()
    if os.path.exists(helpers.full_path(OUT + "test_classification.csv")):
        print("The test set was already scored (outputs/final/ exists). Nothing to do.")
        print("Delete the outputs/final/ folder only if you really want to score it again.")
        return
    helpers.make_folder(OUT)
    train, test = helpers.load_train_test(config)

    # Regression on the test set
    regression_table, actual, predicted = test_regression(test, config)
    regression_table.to_csv(helpers.full_path(OUT + "test_regression.csv"), index=False)
    plot_regression(actual, predicted)

    # Classification on the test set
    classification_table = test_classification(test, config)
    classification_table.to_csv(helpers.full_path(OUT + "test_classification.csv"), index=False)
    plot_confusion(classification_table.iloc[0])
    print(regression_table.to_string(index=False))
    print(classification_table.to_string(index=False))
    print("Step 8 done: test results in outputs/final/")


if __name__ == "__main__":
    main()
