"""Feature engineering and feature sets package for CSE382 City Hotel project."""

from src.features.engineering import add_features
from src.features.feature_sets import (
    CLASSIFICATION_CATEGORICAL,
    CLASSIFICATION_NUMERIC,
    CLUSTERING_CATEGORICAL,
    CLUSTERING_NUMERIC,
    REGRESSION_CATEGORICAL,
    REGRESSION_NUMERIC,
    get_feature_lists,
)

__all__ = [
    "add_features",
    "REGRESSION_NUMERIC",
    "REGRESSION_CATEGORICAL",
    "CLASSIFICATION_NUMERIC",
    "CLASSIFICATION_CATEGORICAL",
    "CLUSTERING_NUMERIC",
    "CLUSTERING_CATEGORICAL",
    "get_feature_lists",
]
