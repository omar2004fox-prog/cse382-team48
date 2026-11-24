"""Reusable scikit-learn preprocessing pipelines and artifact serialization.

Features:
  * Numeric: Median imputation followed by StandardScaler.
  * Categorical: Text normalization, 'None' imputation for missing values,
    and One-Hot Encoding with infrequent category grouping (min_frequency=1%)
    and graceful out-of-vocabulary handling (handle_unknown='infrequent_if_exist').
  * Strict fitting: Preprocessors must only be fitted on training splits to prevent leakage.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features.feature_sets import get_feature_lists


def _stringify_categories(values: np.ndarray | pd.Series) -> np.ndarray:
    """Convert categorical values to string representation while preserving NA."""
    arr = np.asarray(values, dtype=object).copy()
    missing_mask = pd.isna(arr)
    arr[~missing_mask] = [str(x) for x in arr[~missing_mask]]
    arr[missing_mask] = np.nan
    return arr


def build_preprocessor(
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer for numerical and categorical features.

    Parameters
    ----------
    numeric_cols : Sequence[str]
        List of numeric column names.
    categorical_cols : Sequence[str]
        List of categorical column names.

    Returns
    -------
    ColumnTransformer
        Unfitted transformer ready to fit on training data.
    """
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        (
            "stringify",
            FunctionTransformer(
                _stringify_categories,
                feature_names_out="one-to-one",
            ),
        ),
        ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=0.01,
                sparse_output=False,
            ),
        ),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(numeric_cols)),
            ("categorical", categorical_pipeline, list(categorical_cols)),
        ],
        remainder="drop",
    )

    return preprocessor


def get_pipeline_for_task(task: str) -> ColumnTransformer:
    """Construct an unfitted preprocessor tailored to the specific ML task.

    Parameters
    ----------
    task : str
        'regression', 'classification', or 'clustering'.

    Returns
    -------
    ColumnTransformer
        Task-specific ColumnTransformer.
    """
    num_cols, cat_cols = get_feature_lists(task)
    return build_preprocessor(num_cols, cat_cols)


def save_preprocessor(preprocessor: ColumnTransformer, path: Path | str) -> Path:
    """Serialize a fitted ColumnTransformer artifact to disk.

    Parameters
    ----------
    preprocessor : ColumnTransformer
        Fitted transformer.
    path : Path | str
        Destination file path (.pkl or .joblib).

    Returns
    -------
    Path
        Path to saved artifact.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as f:
        pickle.dump(preprocessor, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved preprocessor artifact -> {dest}")
    return dest


def load_preprocessor(path: Path | str) -> ColumnTransformer:
    """Deserialize a fitted ColumnTransformer artifact from disk.

    Parameters
    ----------
    path : Path | str
        Path to saved artifact.

    Returns
    -------
    ColumnTransformer
        Fitted transformer object.
    """
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Artifact not found at {src}")
    with open(src, "rb") as f:
        transformer = pickle.load(f)
    return transformer
