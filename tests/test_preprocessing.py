"""Unit tests for cleaning, feature engineering, and preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.engineering import add_features
from src.features.feature_sets import get_feature_lists
from src.preprocessing.cleaning import clean_common, clean_for_regression
from src.preprocessing.pipeline import build_preprocessor


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Create a minimal representative booking dataset for testing."""
    return pd.DataFrame({
        "IsCanceled": [0, 1, 0, 1, 0, 0],
        "LeadTime": [10, 50, 100, 20, 5, 10],
        "ArrivalDateYear": [2016, 2016, 2017, 2016, 2017, 2016],
        "ArrivalDateMonth": ["July", "August", "September", "July", "August", "July"],
        "ArrivalDateWeekNumber": [27, 32, 38, 28, 33, 27],
        "ArrivalDateDayOfMonth": [1, 15, 20, 5, 12, 1],
        "StaysInWeekendNights": [1, 2, 0, 1, 0, 1],
        "StaysInWeekNights": [2, 3, 2, 0, 0, 2],
        "Adults": [2, 2, 1, 0, 1, 2],
        "Children": [0.0, 1.0, np.nan, 0.0, 0.0, 0.0],
        "Babies": [0, 0, 0, 0, 0, 0],
        "Meal": ["BB", "HB", "BB", "BB", "SC", "BB"],
        "Country": ["PRT", "GBR", "ESP", "FRA", "PRT", "PRT"],
        "MarketSegment": ["Direct", "Online TA", "Offline TA/TO", "Direct", "Corporate", "Direct"],
        "DistributionChannel": ["Direct", "TA/TO", "TA/TO", "Direct", "Corporate", "Direct"],
        "IsRepeatedGuest": [0, 0, 1, 0, 0, 0],
        "PreviousCancellations": [0, 1, 0, 0, 0, 0],
        "PreviousBookingsNotCanceled": [0, 0, 2, 0, 0, 0],
        "ReservedRoomType": ["A", "D", "A", "A", "B", "A"],
        "DepositType": ["No Deposit", "Non Refund", "No Deposit", "No Deposit", "No Deposit", "No Deposit"],
        "Agent": ["9.0", "240.0", np.nan, "14.0", np.nan, "9.0"],
        "Company": [np.nan, np.nan, "45.0", np.nan, np.nan, np.nan],
        "CustomerType": ["Transient", "Transient", "Transient-Party", "Transient", "Contract", "Transient"],
        "DaysInWaitingList": [0, 0, 0, 0, 0, 0],
        "TotalOfSpecialRequests": [1, 0, 2, 0, 0, 1],
        "ADR": [100.0, 150.0, 80.0, 0.0, 5400.0, 100.0],
    })


def test_clean_common(sample_data: pd.DataFrame) -> None:
    # Row 0 and Row 5 are exact duplicates
    # Row 3 has Adults=0, Children=0, Babies=0 (zero guests)
    cleaned = clean_common(sample_data, verbose=False)
    
    assert len(cleaned) == 4  # Dropped 1 duplicate and 1 zero-guest row
    # Confirm no zero-guest row remains
    guests = cleaned["Adults"] + cleaned["Children"].fillna(0) + cleaned["Babies"]
    assert (guests == 0).sum() == 0


def test_clean_for_regression(sample_data: pd.DataFrame) -> None:
    enriched = add_features(sample_data)
    cleaned = clean_for_regression(enriched, max_adr=1000.0, verbose=False)
    
    # Row 3 has ADR=0 -> dropped
    # Row 4 has ADR=5400 (>1000) and TotalNights=0 -> dropped
    assert (cleaned["ADR"] <= 0).sum() == 0
    assert (cleaned["ADR"] > 1000.0).sum() == 0
    assert (cleaned["TotalNights"] <= 0).sum() == 0


def test_feature_engineering(sample_data: pd.DataFrame) -> None:
    enriched = add_features(sample_data)
    
    assert "TotalNights" in enriched.columns
    assert "TotalGuests" in enriched.columns
    assert "HasAgent" in enriched.columns
    assert "HasCompany" in enriched.columns
    assert "IsFamily" in enriched.columns
    
    # Check Row 0: 1 weekend + 2 week = 3 nights
    assert enriched.loc[0, "TotalNights"] == 3
    # Check Row 1: 2 adults + 1 child = 3 guests, family
    assert enriched.loc[1, "TotalGuests"] == 3
    assert enriched.loc[1, "IsFamily"] == 1
    # Check Row 2: HasCompany == 1, HasAgent == 0
    assert enriched.loc[2, "HasCompany"] == 1
    assert enriched.loc[2, "HasAgent"] == 0


def test_pipeline_fit_and_transform(sample_data: pd.DataFrame) -> None:
    enriched = add_features(sample_data)
    num_cols, cat_cols = get_feature_lists("regression")
    
    preprocessor = build_preprocessor(num_cols, cat_cols)
    
    # Fit on training split
    train_df = enriched.iloc[:4]
    X_train_trans = preprocessor.fit_transform(train_df)
    
    assert isinstance(X_train_trans, np.ndarray)
    assert not np.isnan(X_train_trans).any(), "Preprocessed matrix should contain no NaNs"
    
    # Transform test split with unseen categories
    test_df = enriched.iloc[4:]
    X_test_trans = preprocessor.transform(test_df)
    assert isinstance(X_test_trans, np.ndarray)
    assert not np.isnan(X_test_trans).any(), "Preprocessed test matrix should contain no NaNs"
    assert X_train_trans.shape[1] == X_test_trans.shape[1]


def test_split_data(sample_data: pd.DataFrame) -> None:
    from src.data.split import split_data
    enriched = add_features(sample_data)
    
    # Regression split
    X_tr_reg, X_te_reg, y_tr_reg, y_te_reg = split_data(enriched, task="regression", test_size=0.33, random_state=42)
    assert len(X_tr_reg) + len(X_te_reg) == len(enriched)
    assert "ADR" not in X_tr_reg.columns, "ADR target must not be in feature columns for regression"
    assert y_tr_reg is not None
    
    # Classification split (stratified)
    X_tr_clf, X_te_clf, y_tr_clf, y_te_clf = split_data(enriched, task="classification", test_size=0.33, random_state=42)
    assert len(X_tr_clf) + len(X_te_clf) == len(enriched)
    assert "IsCanceled" not in X_tr_clf.columns, "IsCanceled target must not be in feature columns"
    assert "ADR" in X_tr_clf.columns, "ADR should be available for classification at booking confirmation"
    assert y_tr_clf is not None
    
    # Clustering split (unsupervised)
    X_tr_cl, X_te_cl, y_tr_cl, y_te_cl = split_data(enriched, task="clustering", test_size=0.33, random_state=42)
    assert y_tr_cl is None
    assert y_te_cl is None
