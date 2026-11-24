"""Reproducible dataset splitting with leakage prevention.

Implements train/validation/test strategies with fixed random seeds,
stratification for classification, and untouched test-set isolation.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from src.data.schema import TARGET_CLASSIFICATION, TARGET_REGRESSION
from src.features.feature_sets import get_feature_lists


def split_data(
    df: pd.DataFrame,
    task: str,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series | None, pd.Series | None]:
    """Split dataset into Train and Test subsets with strict target isolation.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe with engineered features.
    task : str
        'regression', 'classification', or 'clustering'.
    test_size : float
        Proportion of dataset reserved as untouched test set (default 0.20).
    random_state : int
        Fixed random seed for reproducibility (default 42).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.Series | None, pd.Series | None]
        (X_train, X_test, y_train, y_test). For clustering, targets are None.
    """
    num_cols, cat_cols = get_feature_lists(task)
    feature_cols = num_cols + cat_cols
    X = df[feature_cols].copy()

    task_normalized = task.lower().strip()

    if task_normalized == "regression":
        y = df[TARGET_REGRESSION].astype(float).copy()
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
        )
        return X_train, X_test, y_train, y_test

    elif task_normalized == "classification":
        y = df[TARGET_CLASSIFICATION].astype(int).copy()
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,  # Maintain cancellation class proportion across splits
        )
        return X_train, X_test, y_train, y_test

    elif task_normalized == "clustering":
        # Truly unsupervised: no target labels
        X_train, X_test = train_test_split(
            X,
            test_size=test_size,
            random_state=random_state,
        )
        return X_train, X_test, None, None

    else:
        raise ValueError(f"Unknown task '{task}'. Expected regression, classification, or clustering.")


def get_cv_splitter(
    task: str,
    n_splits: int = 5,
    random_state: int = 42,
) -> KFold | StratifiedKFold:
    """Return appropriate cross-validation splitter for the given task.

    Parameters
    ----------
    task : str
        'regression', 'classification', or 'clustering'.
    n_splits : int
        Number of CV folds (default 5).
    random_state : int
        Random seed.

    Returns
    -------
    KFold | StratifiedKFold
        Configured scikit-learn cross-validator.
    """
    task_normalized = task.lower().strip()
    if task_normalized == "classification":
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    else:
        return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
