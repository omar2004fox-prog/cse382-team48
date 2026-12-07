"""Tests for the PCA helpers and analysis, on small synthetic booking data."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from src.data.split import split_data
from src.features.pca import add_pca, make_pca_pipeline
from src.features.pca_analysis import analyze_pca, prepare_data
from src.preprocessing.pipeline import get_pipeline_for_task


def make_fake_bookings(n=300):
    """Raw-looking bookings with every column the cleaning, features and split need."""
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "IsCanceled": rng.integers(0, 2, n),
        "LeadTime": rng.integers(0, 300, n),
        "ArrivalDateMonth": rng.choice(["July", "August", "September"], n),
        "ArrivalDateWeekNumber": rng.integers(27, 40, n),
        "ArrivalDateDayOfMonth": rng.integers(1, 29, n),
        "StaysInWeekendNights": rng.integers(0, 3, n),
        "StaysInWeekNights": rng.integers(1, 6, n),
        "Adults": rng.integers(1, 4, n),
        "Children": rng.integers(0, 2, n).astype(float),
        "Babies": rng.integers(0, 2, n),
        "Meal": rng.choice(["BB", "HB", "SC"], n),
        "MarketSegment": rng.choice(["Online TA", "Offline TA/TO", "Direct"], n),
        "DistributionChannel": rng.choice(["TA/TO", "Direct"], n),
        "IsRepeatedGuest": rng.integers(0, 2, n),
        "PreviousCancellations": rng.integers(0, 2, n),
        "PreviousBookingsNotCanceled": rng.integers(0, 3, n),
        "ReservedRoomType": rng.choice(["A", "B", "D"], n),
        "DepositType": rng.choice(["No Deposit", "Non Refund"], n),
        "Agent": rng.choice(["9.0", "14.0", None], n),
        "Company": rng.choice(["45.0", None], n),
        "CustomerType": rng.choice(["Transient", "Contract"], n),
        "DaysInWaitingList": rng.integers(0, 5, n),
        "TotalOfSpecialRequests": rng.integers(0, 3, n),
        "ADR": rng.uniform(50, 200, n),
    })


@pytest.fixture
def regression_split():
    df = prepare_data(make_fake_bookings(), "regression")
    return split_data(df, "regression")          # X_train, X_test, y_train, y_test


def test_pca_pipeline_outputs_n_components_columns(regression_split):
    X_train, X_test, _, _ = regression_split
    model = make_pca_pipeline("regression", n_components=5).fit(X_train)
    assert model.transform(X_test).shape == (len(X_test), 5)


def test_analyze_pca_fits_on_train_only(tmp_path):
    raw = make_fake_bookings()
    summary, model = analyze_pca("classification", df=raw, out_dir=tmp_path)

    X_train, X_test, _, _ = split_data(prepare_data(raw, "classification"), "classification")
    # PCA saw exactly the train rows ...
    assert model["pca"].n_samples_ == len(X_train) == summary["n_train_rows"]
    # ... and the preprocessor inside is identical to one fitted on X_train alone.
    train_only_prep = get_pipeline_for_task("classification").fit(X_train)
    assert np.allclose(model["prep"].transform(X_test), train_only_prep.transform(X_test))

    assert summary["n_input_features"] == model["pca"].n_features_in_
    assert 1 <= summary["components_90"] <= summary["components_95"]
    assert (tmp_path / "tables" / "pca_classification_summary.csv").exists()
    assert (tmp_path / "figures" / "pca_explained_variance_classification.png").exists()


def test_add_pca_keeps_pipeline_working(regression_split):
    X_train, X_test, y_train, _ = regression_split
    original = Pipeline([("prep", get_pipeline_for_task("regression")),
                         ("model", LinearRegression())])

    with_pca = add_pca(original, n_components=5).fit(X_train, y_train)

    assert [name for name, _ in with_pca.steps] == ["prep", "pca", "model"]
    assert [name for name, _ in original.steps] == ["prep", "model"]   # original untouched
    assert with_pca["pca"].n_components_ == 5
    assert with_pca["model"].coef_.shape == (5,)                       # model sees 5 columns
    assert len(with_pca.predict(X_test)) == len(X_test)


def test_add_pca_needs_prep_step():
    with pytest.raises(ValueError, match="prep"):
        add_pca(Pipeline([("model", LinearRegression())]), n_components=2)
