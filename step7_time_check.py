"""Step 7: time-based robustness check, using the TRAINING data only.

The main split is random (grouped). Real bookings come in the future, so here we sort the
training rows by booking date (arrival date minus lead time), fit the chosen models on the
earliest 80% and score them on the latest 20%. Then we compare with the CV scores.

Reads:  data/train.csv, models/*.joblib (only their settings are reused), selected_model.json files
Writes: outputs/time_check/time_check.csv
Run alone with: python step7_time_check.py
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)

import helpers

OUT = "outputs/time_check/"


# Booking date = arrival date minus lead time (the day the booking was made)
def booking_dates(df):
    month_numbers = {}
    for i in range(12):
        month_numbers[helpers.MONTHS[i]] = i + 1
    arrival = pd.to_datetime(pd.DataFrame({
        "year": df["ArrivalDateYear"],
        "month": df["ArrivalDateMonth"].map(month_numbers),
        "day": df["ArrivalDateDayOfMonth"]}))
    return arrival - pd.to_timedelta(df["LeadTime"], unit="D")


# Split into the earliest 80% and the latest 20% by booking date. Every row of a
# duplicate group gets the earliest date of its group, so a group is never split.
def split_by_time(df):
    df = df.copy()
    df["booking_date"] = booking_dates(df)
    df["group_date"] = df.groupby("group")["booking_date"].transform("min")
    cutoff = df["group_date"].sort_values().iloc[int(0.8 * len(df))]
    early = df[df["group_date"] < cutoff]
    late = df[df["group_date"] >= cutoff]
    return early, late


# Describe one part: number of rows and the range of booking dates
def describe(part):
    first = part["booking_date"].min().strftime("%Y-%m-%d")
    last = part["booking_date"].max().strftime("%Y-%m-%d")
    return len(part), first + " to " + last


# Rows on the early side whose own booking date falls in the validation period.
# They are there because an identical row (same group) was booked earlier.
def count_moved_rows(early, late):
    return int((early["booking_date"] >= late["group_date"].min()).sum())


# Fit a fresh copy of the chosen regression model on the early rows, score on the late rows
def check_regression(train, config):
    early, late = split_by_time(helpers.regression_rows(train))
    model = clone(joblib.load(helpers.full_path("models/regression_model.joblib")))
    model.fit(helpers.get_features(early), early["ADR"])
    predicted = model.predict(helpers.get_features(late))
    cv = helpers.load_json("outputs/regression/selected_model.json")
    fit_rows, fit_period = describe(early)
    val_rows, val_period = describe(late)
    return {"task": "regression", "fit_rows": fit_rows, "fit_booking_dates": fit_period,
            "fit_rows_dated_in_validation_period": count_moved_rows(early, late),
            "validation_rows": val_rows, "validation_booking_dates": val_period,
            "time_rmse": round(float(np.sqrt(mean_squared_error(late["ADR"], predicted))), 4),
            "time_mae": round(float(mean_absolute_error(late["ADR"], predicted)), 4),
            "time_r2": round(float(r2_score(late["ADR"], predicted)), 4),
            "cv_rmse": cv["cv_rmse"], "cv_mae": cv["cv_mae"], "cv_r2": cv["cv_r2"]}


# Same for the chosen classification model (F1 uses the threshold from config.yaml)
def check_classification(train, config):
    early, late = split_by_time(train)
    model = clone(joblib.load(helpers.full_path("models/classification_model.joblib")))
    model.fit(helpers.get_features(early), early["IsCanceled"])
    probabilities = model.predict_proba(helpers.get_features(late))[:, 1]
    predicted = (probabilities >= config["threshold"]).astype(int)
    cv = helpers.load_json("outputs/classification/selected_model.json")
    fit_rows, fit_period = describe(early)
    val_rows, val_period = describe(late)
    return {"task": "classification", "fit_rows": fit_rows, "fit_booking_dates": fit_period,
            "fit_rows_dated_in_validation_period": count_moved_rows(early, late),
            "validation_rows": val_rows, "validation_booking_dates": val_period,
            "time_pr_auc": round(float(average_precision_score(late["IsCanceled"], probabilities)), 4),
            "time_roc_auc": round(float(roc_auc_score(late["IsCanceled"], probabilities)), 4),
            "time_f1_at_threshold": round(float(f1_score(late["IsCanceled"], predicted)), 4),
            "threshold": config["threshold"],
            "cv_pr_auc": cv["cv_pr_auc"], "cv_roc_auc": cv["cv_roc_auc"],
            "oof_f1_at_threshold": cv["oof_f1_at_threshold"]}


def main():
    config = helpers.load_config()
    helpers.make_folder(OUT)
    train, test = helpers.load_train_test(config)
    rows = [check_regression(train, config), check_classification(train, config)]
    table = pd.DataFrame(rows)
    table.to_csv(helpers.full_path(OUT + "time_check.csv"), index=False)
    print(table.T.to_string())
    print("Step 7 done: outputs/time_check/time_check.csv")


if __name__ == "__main__":
    main()
