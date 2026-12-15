"""Step 1: load H2.csv, clean it, remove duplicates and make ONE grouped train/test split.

Reads:  data/raw/H2.csv (downloaded automatically if missing)
Writes: data/train.csv, data/test.csv, models/allowed_values.json,
        outputs/data/row_counts.csv, outputs/data/data_check.csv
Run alone with: python step1_prepare_data.py
"""

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import helpers

# Columns with a fixed list of possible values: an unknown value is an error at prediction time
FIXED_COLUMNS = ["ArrivalDateMonth", "Meal", "MarketSegment", "DistributionChannel",
                 "ReservedRoomType", "DepositType", "CustomerType"]
# Columns where new values can appear (a new agent, a new company): only a warning
OPEN_COLUMNS = ["Agent", "Company"]


# Check that the file really is H2: 79,330 rows, 31 columns, arrivals July 2015 - August 2017
def check_raw_data(df):
    years = df["ArrivalDateYear"]
    checks = [
        ("rows", len(df), 79330),
        ("columns", len(df.columns), 31),
        ("first arrival year", int(years.min()), 2015),
        ("last arrival year", int(years.max()), 2017),
    ]
    rows = []
    for name, found, expected in checks:
        rows.append({"check": name, "found": found, "expected": expected,
                     "passed": found == expected})
        print("  check", name, "found", found, "expected", expected)
    return pd.DataFrame(rows)


# Split the rows 80/20 so that rows with identical inputs (one group) never end up
# on both sides. Otherwise the test set would contain copies of training rows.
def grouped_split(df, config):
    splitter = GroupShuffleSplit(n_splits=1, test_size=config["test_size"],
                                 random_state=config["random_state"])
    train_index, test_index = next(splitter.split(df, groups=df["group"]))
    return df.iloc[train_index], df.iloc[test_index]


# Count rows and cancellation rate at each step, for the report
def make_row_count_table(counts, cleaned, train, test):
    rows = []
    for step, n in counts:
        rows.append({"step": step, "rows": n})
    rows[-1]["cancel_rate"] = round(cleaned["IsCanceled"].mean(), 4)
    for name, part in [("train", train), ("test", test)]:
        rows.append({"step": name, "rows": len(part),
                     "cancel_rate": round(part["IsCanceled"].mean(), 4)})
    for name, part in [("train rows used for ADR", train), ("test rows used for ADR", test)]:
        rows.append({"step": name, "rows": len(helpers.regression_rows(part))})
    shared = set(train["group"]) & set(test["group"])
    rows.append({"step": "groups found in both train and test", "rows": len(shared)})
    return pd.DataFrame(rows)


# Save the allowed values of each column, taken from the TRAINING data only
def save_allowed_values(train, config):
    allowed = {}
    for column in FIXED_COLUMNS + OPEN_COLUMNS:
        values = train[column].dropna().astype(str).unique()
        allowed[column] = sorted(values)
    helpers.make_folder("models")
    helpers.save_json(allowed, "models/allowed_values.json")


def main():
    config = helpers.load_config()
    helpers.make_folder("outputs/data")

    # Load and check the raw file
    raw = helpers.load_raw_data(config)
    data_check = check_raw_data(raw)
    data_check.to_csv(helpers.full_path("outputs/data/data_check.csv"), index=False)

    # Clean, give duplicate groups a number, split
    cleaned, counts = helpers.clean_data(raw)
    cleaned = cleaned.copy()
    cleaned["group"] = helpers.make_group_ids(cleaned)
    train, test = grouped_split(cleaned, config)

    # Save everything the later steps need
    train.to_csv(helpers.full_path(config["train_path"]), index=False)
    test.to_csv(helpers.full_path(config["test_path"]), index=False)
    table = make_row_count_table(counts, cleaned, train, test)
    table.to_csv(helpers.full_path("outputs/data/row_counts.csv"), index=False)
    save_allowed_values(train, config)
    print(table.to_string(index=False))
    print("Step 1 done: data/train.csv and data/test.csv written.")


if __name__ == "__main__":
    main()
