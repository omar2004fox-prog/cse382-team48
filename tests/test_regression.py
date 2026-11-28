import numpy as np
import pandas as pd
import pytest

from src.features.feature_sets import REGRESSION_CATEGORICAL, REGRESSION_NUMERIC
from src.regression.linear_baseline import (
    build_baseline_pipeline,
    coefficient_table,
    cross_validate_model,
    regression_metrics,
)


def make_fake_bookings(n=400):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({col: rng.integers(0, 5, n) for col in REGRESSION_NUMERIC})
    df["LeadTime"] = rng.integers(0, 300, n)
    df["ArrivalDateMonth"] = rng.choice(["July", "August", "January"], n)
    df["Meal"] = rng.choice(["BB", "HB"], n)
    df["MarketSegment"] = rng.choice(["Online TA", "Direct", "Corporate"], n)
    df["DistributionChannel"] = rng.choice(["TA/TO", "Direct"], n)
    df["ReservedRoomType"] = rng.choice(["A", "D"], n)
    df["DepositType"] = rng.choice(["No Deposit", "Non Refund"], n)
    df["Agent"] = rng.choice(["9.0", "240.0", None], n)
    df["CustomerType"] = rng.choice(["Transient", "Contract"], n)
    # ADR depends on the features, so a linear model should clearly beat the mean
    y = 60 + 0.2 * df["TotalGuests"] * 10 + (df["MarketSegment"] == "Direct") * 25 + rng.normal(0, 5, n)
    return df[REGRESSION_NUMERIC + REGRESSION_CATEGORICAL], y


def test_regression_features_have_no_outcome_or_target_columns():
    used = set(REGRESSION_NUMERIC + REGRESSION_CATEGORICAL)
    forbidden = {"ADR", "IsCanceled", "ReservationStatus", "ReservationStatusDate",
                 "AssignedRoomType", "BookingChanges", "RequiredCarParkingSpaces"}
    assert used.isdisjoint(forbidden)


def test_metrics_perfect_prediction():
    y = np.array([50.0, 80.0, 120.0])
    m = regression_metrics(y, y)
    assert m["MAE"] == 0 and m["MSE"] == 0 and m["RMSE"] == 0 and m["R2"] == 1


def test_metrics_rmse_is_sqrt_of_mse():
    m = regression_metrics([0, 0, 0, 0], [1, 2, 3, 4])
    assert m["RMSE"] == pytest.approx(np.sqrt(m["MSE"]))
    assert m["MAE"] == pytest.approx(2.5)


def test_unknown_baseline_model_raises():
    with pytest.raises(ValueError):
        build_baseline_pipeline("nope")


def test_linear_baseline_beats_mean_predictor_in_cv():
    X, y = make_fake_bookings()
    lin = cross_validate_model(build_baseline_pipeline("linear"), X, y, n_folds=3)
    dummy = cross_validate_model(build_baseline_pipeline("dummy"), X, y, n_folds=3)
    assert len(lin) == 3
    assert lin["R2"].mean() > 0.5
    assert dummy["R2"].mean() <= 0.01          # mean predictor explains ~nothing
    assert lin["RMSE"].mean() < dummy["RMSE"].mean()


def test_pipeline_predicts_unseen_category_without_error():
    X, y = make_fake_bookings()
    model = build_baseline_pipeline("linear").fit(X, y)
    new = X.head(3).copy()
    new["MarketSegment"] = "Brand New Segment"   # never seen during fit
    new["Agent"] = "99999.0"
    preds = model.predict(new)
    assert preds.shape == (3,) and np.isfinite(preds).all()


def test_coefficient_table_matches_feature_count():
    X, y = make_fake_bookings()
    model = build_baseline_pipeline("linear").fit(X, y)
    table = coefficient_table(model)
    assert len(table) == model["prep"].get_feature_names_out().shape[0]
    assert table["coefficient"].abs().is_monotonic_decreasing
