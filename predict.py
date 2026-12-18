"""Command-line prediction for one booking: predicted ADR and cancellation probability.

Examples:
  python predict.py                                   (uses examples/booking_example.json)
  python predict.py --input my_booking.json
  python predict.py --set LeadTime=200 Agent=99999    (change some values of the example)
  python predict.py --set Children=                   (an empty value means "missing")

The models are loaded from models/ (made by step3 and step4). Nothing is trained here.
"""

import argparse
import json
import math
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd

import helpers

MISSING_MESSAGE = "Model not found. Run step3_regression.py and step4_classification.py first."

# Number inputs. Children may be missing (the pipeline fills it with the training median).
NUMBER_INPUTS = ["LeadTime", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
                 "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
                 "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
                 "DaysInWaitingList"]
OPTIONAL_NUMBERS = ["Children"]
# Text inputs with a fixed list of values: an unknown value is an ERROR
FIXED_INPUTS = ["ArrivalDateMonth", "Meal", "MarketSegment", "DistributionChannel",
                "ReservedRoomType", "DepositType", "CustomerType"]
# Text inputs where new values can appear: an unknown value is only a WARNING
# (missing is allowed and means "no agent" / "no company")
OPEN_INPUTS = ["Agent", "Company"]
# Allowed ranges for some numbers
RANGES = {"ArrivalDateWeekNumber": (1, 53), "ArrivalDateDayOfMonth": (1, 31),
          "IsRepeatedGuest": (0, 1)}


# True if a value counts as "not given": None, empty text or NaN
def is_missing(value):
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return False


# The allowed values of each text column, saved by step1 from the TRAINING data
def load_allowed_values():
    return helpers.load_json("models/allowed_values.json")


# Check one number input; returns an error message, or None if the value is fine
def check_number(column, value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return column + " must be a number, got '" + str(value) + "'."
    if number != int(number):
        return column + " must be a whole number, got " + str(value) + "."
    if number < 0:
        return column + " cannot be negative, got " + str(value) + "."
    if column in RANGES:
        low, high = RANGES[column]
        if number < low or number > high:
            return column + " must be between " + str(low) + " and " + str(high) + ", got " + str(value) + "."
    return None


# Check the numbers one by one. Returns lists of errors and warnings.
def check_numbers(row):
    errors = []
    warnings = []
    for column in NUMBER_INPUTS:
        value = row.get(column)
        if is_missing(value):
            if column in OPTIONAL_NUMBERS:
                warnings.append(column + " is missing: the model fills it with the training median.")
            else:
                errors.append(column + " is missing.")
            continue
        message = check_number(column, value)
        if message is not None:
            errors.append(message)
    return errors, warnings


# Checks that need several numbers together: at least one adult or child, at least one night
def check_combinations(row):
    errors = []
    try:
        adults = float(row.get("Adults"))
        children = 0
        if not is_missing(row.get("Children")):
            children = float(row.get("Children"))
        nights = float(row.get("StaysInWeekendNights")) + float(row.get("StaysInWeekNights"))
    except (TypeError, ValueError):
        return errors   # the single-number checks already reported the problem
    if adults == 0 and children == 0:
        errors.append("Adults is 0 and there are no children: a booking needs at least one adult or child.")
    if nights == 0:
        errors.append("The stay has 0 nights: StaysInWeekendNights + StaysInWeekNights must be at least 1.")
    return errors


# Check the text inputs against the values seen in the training data
def check_text(row, allowed):
    errors = []
    warnings = []
    for column in FIXED_INPUTS:
        value = row.get(column)
        if is_missing(value):
            errors.append(column + " is missing. Allowed values: " + ", ".join(allowed[column]) + ".")
        elif str(value) not in allowed[column]:
            errors.append(column + " '" + str(value) + "' is not allowed. Allowed values: "
                          + ", ".join(allowed[column]) + ".")
    for column in OPEN_INPUTS:
        value = row.get(column)
        if not is_missing(value) and str(value) not in allowed[column]:
            warnings.append(column + " '" + str(value) + "' was not seen in training: "
                            + "the model treats it as a rare value.")
    return errors, warnings


# Main check of one booking (a dictionary column -> value).
# Returns (errors, warnings). Any error means: do NOT predict.
def validate_input(row):
    allowed = load_allowed_values()
    errors, warnings = check_numbers(row)
    errors = errors + check_combinations(row)
    text_errors, text_warnings = check_text(row, allowed)
    errors = errors + text_errors
    warnings = warnings + text_warnings
    known = NUMBER_INPUTS + FIXED_INPUTS + OPEN_INPUTS
    for column in row:
        if column not in known:
            warnings.append(column + " is not used by the models and was ignored.")
    return errors, warnings


# Turn a valid booking dictionary into the one-row table the pipelines expect
def make_input_table(row):
    data = {}
    for column in NUMBER_INPUTS + FIXED_INPUTS + OPEN_INPUTS:
        if is_missing(row.get(column)):
            data[column] = np.nan
        elif column in NUMBER_INPUTS:
            data[column] = float(row[column])
        else:
            data[column] = str(row[column])
    table = helpers.add_features(pd.DataFrame([data]))
    return helpers.get_features(table)


# True if both saved models exist
def models_exist():
    for name in ["regression_model.joblib", "classification_model.joblib", "allowed_values.json"]:
        if not os.path.exists(helpers.full_path("models/" + name)):
            return False
    return True


# Load the two saved pipelines (preprocessing + model) from models/
def load_models():
    regression_model = joblib.load(helpers.full_path("models/regression_model.joblib"))
    classification_model = joblib.load(helpers.full_path("models/classification_model.joblib"))
    return regression_model, classification_model


# Predict one booking and measure how long each prediction takes (in milliseconds)
def predict_booking(row, regression_model, classification_model, threshold):
    table = make_input_table(row)
    start = time.perf_counter()
    adr = float(regression_model.predict(table)[0])
    adr_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    probability = float(classification_model.predict_proba(table)[0, 1])
    cancel_ms = (time.perf_counter() - start) * 1000
    return {"adr": adr, "probability": probability, "will_cancel": probability >= threshold,
            "threshold": threshold, "adr_ms": adr_ms, "cancel_ms": cancel_ms}


# Read the booking for the CLI: a JSON file, then the --set Column=Value changes
def read_booking(arguments):
    path = arguments.input
    if not os.path.isabs(path):
        path = helpers.full_path(path)
    with open(path, encoding="utf-8") as file:
        row = json.load(file)
    for item in arguments.set:
        if "=" not in item:
            sys.exit("Error: '" + item + "' must look like Column=Value.")
        column, value = item.split("=", 1)
        row[column] = value
    return row


# Print the prediction in plain words
def print_result(result):
    decision = "likely to stay"
    if result["will_cancel"]:
        decision = "likely to cancel"
    print(f"Predicted ADR: {result['adr']:.2f} EUR per night ({result['adr_ms']:.1f} ms)")
    print(f"Cancellation probability: {100 * result['probability']:.1f}% -> {decision} "
          f"(threshold {result['threshold']:.2f}) ({result['cancel_ms']:.1f} ms)")


def main():
    parser = argparse.ArgumentParser(description="Predict ADR and cancellation for one booking.")
    parser.add_argument("--input", default="examples/booking_example.json",
                        help="JSON file with one booking")
    parser.add_argument("--set", nargs="*", default=[], help="changes like LeadTime=30")
    arguments = parser.parse_args()

    # Stop with a clear message if the models were not made yet
    if not models_exist():
        sys.exit(MISSING_MESSAGE)

    # Validate first: any error stops the program without a prediction
    row = read_booking(arguments)
    errors, warnings = validate_input(row)
    for message in warnings:
        print("Warning:", message)
    if len(errors) > 0:
        for message in errors:
            print("Error:", message)
        sys.exit(1)

    # Predict with the saved models and the threshold from config.yaml
    config = helpers.load_config()
    regression_model, classification_model = load_models()
    result = predict_booking(row, regression_model, classification_model, config["threshold"])
    print_result(result)


if __name__ == "__main__":
    main()
