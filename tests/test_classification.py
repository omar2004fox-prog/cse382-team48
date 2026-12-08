import numpy as np
import pytest

from src.classification.logistic_baseline import build_baseline_pipeline, classification_metrics
from src.data.loader import RAW_PATH, load
from src.data.schema import OUTCOME_COLS, TARGET_CLASSIFICATION
from src.data.split import split_data
from src.features.engineering import add_features
from src.features.feature_sets import get_feature_lists
from src.preprocessing.cleaning import clean_common


def test_classification_features_have_no_outcome_check_in_or_target_columns():
    numeric, categorical = get_feature_lists("classification")
    forbidden = {
        *OUTCOME_COLS, TARGET_CLASSIFICATION, "AssignedRoomType", "BookingChanges",
        "RequiredCarParkingSpaces", "Country",
    }
    assert set(numeric + categorical).isdisjoint(forbidden)


def test_classification_metrics():
    y_true = [1, 0, 0, 1, 0]
    y_proba = [0.9, 0.8, 0.5, 0.4, 0.1]
    assert classification_metrics(y_true, y_proba) == pytest.approx({
        "Accuracy": 2 / 5,
        "Precision": 1 / 3,
        "Recall": 1 / 2,
        "F1": 2 / 5,
        "ROC-AUC": 4 / 6,
        "PR-AUC": 3 / 4,
    })


@pytest.mark.skipif(not RAW_PATH.is_file(), reason="local H2.csv is unavailable")
def test_pipeline_on_h2_sample():
    raw = load(download_if_missing=False).sample(n=3000, random_state=42)
    df = add_features(clean_common(raw, verbose=False))
    X_train, _, y_train, y_holdout = split_data(df, task="classification", random_state=42)
    cancellation_rate = df[TARGET_CLASSIFICATION].mean()
    assert abs(y_train.mean() - cancellation_rate) <= 0.02
    assert abs(y_holdout.mean() - cancellation_rate) <= 0.02

    pipeline = build_baseline_pipeline().fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_train)
    assert "prep" in pipeline.named_steps
    assert probabilities.shape == (len(X_train), 2)
    assert ((0 <= probabilities) & (probabilities <= 1)).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
