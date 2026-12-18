"""A few short tests. Run from the new_version folder with: python -m pytest tests -q

They need the models, so run python run_all.py (or at least steps 1, 3 and 4) first.
"""

import json
import os
import subprocess
import sys

import joblib
from streamlit.testing.v1 import AppTest

# Make "import helpers" work: add the new_version folder to Python's search path
PROJECT_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_FOLDER)

import helpers
import predict


# Read the example booking used by the CLI
def load_example():
    with open(os.path.join(PROJECT_FOLDER, "examples", "booking_example.json"), encoding="utf-8") as file:
        return json.load(file)


# validate_input must reject an unknown Meal and list the allowed values
def test_validate_input_rejects_unknown_meal():
    row = load_example()
    row["Meal"] = "XYZ"
    errors, warnings = predict.validate_input(row)
    assert len(errors) == 1
    assert "Meal 'XYZ' is not allowed" in errors[0]
    assert "BB" in errors[0]


# A valid booking has no errors; an unseen agent only gives a warning
def test_unseen_agent_is_only_a_warning():
    row = load_example()
    row["Agent"] = "99999"
    errors, warnings = predict.validate_input(row)
    assert errors == []
    assert "Agent '99999'" in warnings[0]


# The classifier must not use ADR: check the feature list AND the saved model
def test_classifier_does_not_use_adr():
    assert "ADR" not in helpers.FEATURES
    model = joblib.load(helpers.full_path("models/classification_model.joblib"))
    assert "ADR" not in list(model.feature_names_in_)


# The threshold comes from config.yaml and predict_booking uses exactly that value
def test_threshold_is_read_from_config():
    config = helpers.load_config()
    regression_model, classification_model = predict.load_models()
    result = predict.predict_booking(load_example(), regression_model, classification_model,
                                     config["threshold"])
    assert 0.1 <= config["threshold"] <= 0.9
    assert result["threshold"] == config["threshold"]
    assert result["will_cancel"] == (result["probability"] >= config["threshold"])


# predict.py gives a result for the valid example (run as a real command)
def test_cli_valid_example():
    output = subprocess.run([sys.executable, "predict.py"], cwd=PROJECT_FOLDER,
                            capture_output=True, text=True)
    assert output.returncode == 0
    assert "Predicted ADR" in output.stdout
    assert "Cancellation probability" in output.stdout


# predict.py stops with an error (exit code 1) for an invalid value
def test_cli_invalid_value():
    output = subprocess.run([sys.executable, "predict.py", "--set", "Meal=XYZ"],
                            cwd=PROJECT_FOLDER, capture_output=True, text=True)
    assert output.returncode == 1
    assert "Meal 'XYZ' is not allowed" in output.stdout


# The app's Predict page runs, shows a prediction and the time in ms, without a button
def test_app_predict_page_runs():
    app = AppTest.from_file(os.path.join(PROJECT_FOLDER, "app.py"), default_timeout=60)
    app.run()
    assert not app.exception
    assert len(app.button) == 0
    assert app.metric[0].label == "Predicted ADR"
    assert "ms" in app.caption[0].value
