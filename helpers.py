"""Small functions that several step scripts share.

Load the settings, load and clean the data, add features, and build the
preprocessing part of the model pipelines.
"""

import json
import os
import time
import urllib.request

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# The folder this file is in. Every path in config.yaml is relative to it,
# so the scripts work no matter which folder you start them from.
PROJECT_FOLDER = os.path.dirname(os.path.abspath(__file__))

# Input columns of BOTH supervised models (ADR regression and cancellation classification).
# Only columns whose value is known at the time of booking (see the leakage audit in REPORT.md).
NUMERIC_FEATURES = [
    "LeadTime", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
    "DaysInWaitingList", "TotalNights", "TotalGuests", "HasAgent", "HasCompany",
    "IsFamily", "IsWeekendOnly",
]
CATEGORICAL_FEATURES = [
    "ArrivalDateMonth", "Meal", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "Agent", "CustomerType",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Input columns of the clustering (no outcome columns at all)
CLUSTER_SKEWED = ["LeadTime", "TotalNights", "TotalGuests", "ADR", "PreviousCancellations"]
CLUSTER_BINARY = ["IsRepeatedGuest"]
CLUSTER_CATEGORICAL = ["MarketSegment", "CustomerType", "Meal"]

# Raw columns that hold numbers (all other raw columns hold text)
NUMBER_COLUMNS = [
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights", "Adults",
    "Children", "Babies", "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "BookingChanges", "DaysInWaitingList", "ADR",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
]

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


# Turn a path from config.yaml (like "data/train.csv") into a full path
def full_path(relative_path):
    return os.path.join(PROJECT_FOLDER, relative_path)


# Read config.yaml into a dictionary, so every setting lives in one file
def load_config():
    with open(full_path("config.yaml"), encoding="utf-8") as file:
        return yaml.safe_load(file)


# Make a folder (and its parents) if it does not exist yet
def make_folder(relative_path):
    os.makedirs(full_path(relative_path), exist_ok=True)


# Save a dictionary as a JSON file (easy to read for people and for the app)
def save_json(data, relative_path):
    with open(full_path(relative_path), "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


# Read a JSON file back into a dictionary
def load_json(relative_path):
    with open(full_path(relative_path), encoding="utf-8") as file:
        return json.load(file)


# Download H2.csv from the address in the brief if it is not on disk yet
def download_data_if_missing(config):
    path = full_path(config["raw_data_path"])
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print("Downloading H2.csv ...")
    urllib.request.urlretrieve(config["raw_data_url"], path)


# Load H2.csv: remove the padding spaces, mark "NULL" as missing, turn numbers into numbers
def load_raw_data(config):
    download_data_if_missing(config)
    df = pd.read_csv(full_path(config["raw_data_path"]), dtype=str, keep_default_na=False)
    df.columns = df.columns.str.strip()
    for column in df.columns:
        df[column] = df[column].str.strip()
        df[column] = df[column].replace(["NULL", "NA", ""], np.nan)
    for column in NUMBER_COLUMNS:
        df[column] = pd.to_numeric(df[column])
    return df


# Add the engineered features. Each one uses only values from the same row,
# so it can be computed for a new booking too (no leakage, no statistics).
def add_features(df):
    df = df.copy()
    children = df["Children"].fillna(0)
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + children + df["Babies"]
    df["HasAgent"] = df["Agent"].notna().astype(int)
    df["HasCompany"] = df["Company"].notna().astype(int)
    df["IsFamily"] = ((children > 0) | (df["Babies"] > 0)).astype(int)
    weekend_only = (df["StaysInWeekendNights"] > 0) & (df["StaysInWeekNights"] == 0)
    df["IsWeekendOnly"] = weekend_only.astype(int)
    return df


# Remove exact duplicates and impossible bookings, then add the features.
# Returns the cleaned table and a list of (step, rows) so we can report row counts.
def clean_data(df):
    counts = [("raw H2.csv", len(df))]
    df = df.drop_duplicates()
    counts.append(("after removing exact duplicate rows", len(df)))
    guests = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    df = df[guests > 0]
    counts.append(("after removing bookings with zero guests", len(df)))
    df = add_features(df)
    # Rows that repeat the model inputs AND both targets are copies for the model
    df = df.drop_duplicates(subset=FEATURES + ["ADR", "IsCanceled"])
    counts.append(("after removing rows with the same inputs and targets", len(df)))
    return df, counts


# Give each set of rows with identical model inputs the same group number.
# Rows in the same group always stay together (same side of a split, same CV fold).
def make_group_ids(df):
    return df.groupby(FEATURES, dropna=False).ngroup()


# Keep only rows with a valid price for the ADR model:
# ADR above 0 (no free rooms), at most 1000 (removes the 5,400 typo), at least one night.
def regression_rows(df):
    valid = (df["ADR"] > 0) & (df["ADR"] <= 1000) & (df["TotalNights"] > 0)
    return df[valid]


# Load the train and test tables written by step1 (Agent and Company stay text)
def load_train_test(config):
    text_columns = {"Agent": str, "Company": str}
    train = pd.read_csv(full_path(config["train_path"]), dtype=text_columns)
    test = pd.read_csv(full_path(config["test_path"]), dtype=text_columns)
    return train, test


# Preprocessing for the supervised models:
# numbers -> fill missing with the median, then standardise;
# text    -> fill missing with "None", then one-hot encode.
# Categories seen in under 1% of training rows share one "infrequent" column,
# and a value never seen in training also goes to that column.
def build_preprocessor():
    numeric_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
        ("encoder", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  min_frequency=0.01, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_steps, NUMERIC_FEATURES),
        ("categorical", categorical_steps, CATEGORICAL_FEATURES),
    ])


# Preprocessing for clustering. Long-tailed counts get log1p before scaling,
# so a few huge values do not dominate the distances. The 0/1 flag stays 0/1.
def build_cluster_preprocessor():
    skewed_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p)),
        ("scaler", StandardScaler()),
    ])
    categorical_steps = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
        ("encoder", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                  min_frequency=0.01, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("skewed", skewed_steps, CLUSTER_SKEWED),
        ("binary", SimpleImputer(strategy="most_frequent"), CLUSTER_BINARY),
        ("categorical", categorical_steps, CLUSTER_CATEGORICAL),
    ])


# Model input table: make sure text columns really are text (Agent "9", not 9.0)
def get_features(df):
    X = df[FEATURES].copy()
    for column in CATEGORICAL_FEATURES:
        X[column] = X[column].astype(object)
    return X


# The cross-validation folds: 3 folds, and rows of one group always share a fold.
# GroupKFold has no randomness, so the folds are the same in every run and every step.
def make_cv(config):
    return GroupKFold(n_splits=config["cv_folds"])


# Wrap a model in a pipeline: preprocessing first, then the model.
# Because preprocessing sits inside the pipeline, it is refit on the training part
# of every CV fold, so the validation fold never leaks into it.
def make_pipeline(model):
    return Pipeline([("prep", build_preprocessor()), ("model", model)])


# Turn scikit-learn scores into normal numbers. scikit-learn always maximises scores,
# so errors like RMSE are stored as negative numbers ("neg_..."); we flip them back.
def fix_sign(scorer_name, value):
    if scorer_name.startswith("neg_"):
        return -value
    return value


# Cross-validate one pipeline with default settings (the "baseline").
# scoring is a dictionary like {"rmse": "neg_root_mean_squared_error"}.
def cross_validate_baseline(pipeline, X, y, groups, scoring, config):
    scores = cross_validate(pipeline, X, y, groups=groups, cv=make_cv(config), scoring=scoring)
    row = {}
    for short_name in scoring:
        values = fix_sign(scoring[short_name], scores["test_" + short_name])
        row[short_name] = round(float(np.mean(values)), 4)
        row[short_name + "_std"] = round(float(np.std(values)), 4)
    row["fit_seconds_per_fold"] = round(float(np.mean(scores["fit_time"])), 2)
    return row


# Try every combination in the grid with the same CV folds (the "tuned" version).
# refit_metric is the metric that chooses the best combination.
# Returns the fitted search and one summary row for the best combination.
def grid_search(pipeline, grid, X, y, groups, scoring, refit_metric, config):
    search = GridSearchCV(pipeline, grid, scoring=scoring, refit=refit_metric,
                          cv=make_cv(config))
    start = time.perf_counter()
    search.fit(X, y, groups=groups)
    seconds = time.perf_counter() - start
    best = search.best_index_
    row = {}
    for short_name in scoring:
        mean = search.cv_results_["mean_test_" + short_name][best]
        row[short_name] = round(float(fix_sign(scoring[short_name], mean)), 4)
        row[short_name + "_std"] = round(float(search.cv_results_["std_test_" + short_name][best]), 4)
    row["fit_seconds_per_fold"] = round(float(search.cv_results_["mean_fit_time"][best]), 2)
    row["search_seconds"] = round(seconds, 1)
    return search, row
