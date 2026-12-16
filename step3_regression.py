"""Step 3: predict ADR (regression). Compare 3 models, baseline and tuned, with 3-fold grouped CV.

Reads:  data/train.csv (the test set is NOT used here)
Writes: models/regression_model.joblib, outputs/regression/ (tables, figures, best settings)
Run alone with: python step3_regression.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import cross_val_predict
from xgboost import XGBRegressor

import helpers

OUT = "outputs/regression/"

# The four scores we record. RMSE (the first one) chooses the model.
SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "r2": "r2",
}


# The three models with default settings (the baselines)
def baseline_models():
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(random_state=42, n_jobs=-1),
        "XGBoost": XGBRegressor(random_state=42, n_jobs=-1),
    }


# The models to tune and their small grids (a few values per setting, so it runs in minutes).
# Linear Regression has no settings, so its tuned version is Ridge (linear + penalty alpha).
def tuning_grids():
    return {
        "Linear Regression": (Ridge(), {"model__alpha": [0.01, 0.1, 1, 10, 100]}),
        "Random Forest": (RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
                          {"model__max_depth": [20, None],
                           "model__min_samples_leaf": [2, 5],
                           "model__max_features": [0.3, 0.5]}),
        "XGBoost": (XGBRegressor(random_state=42, n_jobs=-1),
                    {"model__n_estimators": [300, 600],
                     "model__learning_rate": [0.05, 0.1],
                     "model__max_depth": [6, 8]}),
    }


# Cross-validate the reference (always predicts the mean) and the three baselines
def run_baselines(X, y, groups, config):
    rows = []
    reference = helpers.make_pipeline(DummyRegressor(strategy="mean"))
    row = {"model": "Mean predictor (reference)", "config": "reference"}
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
                                             SCORING, "rmse", config)
        searches[name] = search
        row = {"model": name, "config": "tuned"}
        row.update(scores)
        row["best_params"] = str(search.best_params_)
        rows.append(row)
        file_name = OUT + "tuning_" + name.replace(" ", "_").lower() + ".csv"
        pd.DataFrame(search.cv_results_).to_csv(helpers.full_path(file_name), index=False)
    return rows, searches


# Pick the row with the lowest CV RMSE (reference row excluded) and return a fitted pipeline.
# A tuned winner is already refit on all training rows by GridSearchCV.
def choose_and_fit(table, searches, X, y):
    candidates = table[table["config"] != "reference"]
    best = candidates.sort_values("rmse").iloc[0]
    if best["config"] == "tuned":
        pipeline = searches[best["model"]].best_estimator_
    else:
        pipeline = helpers.make_pipeline(baseline_models()[best["model"]])
        pipeline.fit(X, y)
    return best, pipeline


# Figure: baseline versus tuned RMSE for each model
def plot_baseline_vs_tuned(table):
    names = list(baseline_models().keys())
    base = []
    tuned = []
    for name in names:
        base.append(table[(table["model"] == name) & (table["config"] == "baseline")]["rmse"].iloc[0])
        tuned.append(table[(table["model"] == name) & (table["config"] == "tuned")]["rmse"].iloc[0])
    positions = np.arange(len(names))   # 0, 1, 2: one place on the x-axis per model
    plt.figure(figsize=(7, 4))
    plt.bar(positions - 0.2, base, width=0.4, label="baseline")
    plt.bar(positions + 0.2, tuned, width=0.4, label="tuned")
    plt.xticks(positions, names)
    plt.ylabel("CV RMSE (EUR, lower is better)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(helpers.full_path(OUT + "baseline_vs_tuned.png"), dpi=110)
    plt.close()


# Figure: out-of-fold predicted vs actual ADR for the chosen model (training data only)
def plot_predicted_vs_actual(pipeline, X, y, groups, config):
    predicted = cross_val_predict(pipeline, X, y, groups=groups, cv=helpers.make_cv(config))
    plt.figure(figsize=(5, 5))
    plt.scatter(y, predicted, s=3, alpha=0.3)
    plt.plot([0, 400], [0, 400], color="red")
    plt.xlabel("actual ADR")
    plt.ylabel("predicted ADR (out-of-fold)")
    plt.title("Chosen model: predicted vs actual")
    plt.tight_layout()
    plt.savefig(helpers.full_path(OUT + "predicted_vs_actual.png"), dpi=110)
    plt.close()


# Save which model was chosen and its CV scores (read by step7, step8 and the app)
def save_summary(best, train_rows):
    helpers.save_json({"model": best["model"], "config": best["config"],
                       "cv_rmse": float(best["rmse"]), "cv_mae": float(best["mae"]),
                       "cv_r2": float(best["r2"]), "rule": "lowest mean CV RMSE",
                       "train_rows": train_rows},
                      OUT + "selected_model.json")


def main():
    config = helpers.load_config()
    helpers.make_folder(OUT)
    helpers.make_folder("models")

    # Training rows with a valid ADR; the test set is not loaded here on purpose
    train, test = helpers.load_train_test(config)
    train = helpers.regression_rows(train)
    X = helpers.get_features(train)
    y = train["ADR"]
    groups = train["group"]

    # Compare baselines and tuned models with the same folds
    rows = run_baselines(X, y, groups, config)
    tuned_rows, searches = run_tuning(X, y, groups, config)
    table = pd.DataFrame(rows + tuned_rows)
    table.to_csv(helpers.full_path(OUT + "comparison.csv"), index=False)
    plot_baseline_vs_tuned(table)

    # Choose the model with the lowest CV RMSE and save it
    best, pipeline = choose_and_fit(table, searches, X, y)
    joblib.dump(pipeline, helpers.full_path("models/regression_model.joblib"))
    save_summary(best, len(train))
    plot_predicted_vs_actual(pipeline, X, y, groups, config)
    print(table[["model", "config", "rmse", "mae", "r2", "fit_seconds_per_fold"]].to_string(index=False))
    print("Step 3 done. Chosen:", best["model"], best["config"])


if __name__ == "__main__":
    main()
