"""PCA step for the team pipelines (Milestone 2).

The team preprocessor (scaling + one-hot) already returns a DENSE numpy array
(OneHotEncoder(sparse_output=False)), so PCA can follow it directly.

  make_pca_pipeline(task, k)  -> Pipeline([prep, pca])            (for analysis / clustering)
  add_pca(pipeline, k)        -> Pipeline([prep, pca, model, ...]) (for any model pipeline)

n_components can be an int (keep k components) or a float in (0, 1)
(keep as many components as needed to explain that share of the variance).
Usage and how k was chosen: docs/pca.md
"""

from __future__ import annotations

from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from src.preprocessing.pipeline import get_pipeline_for_task


def make_pca_pipeline(task, n_components, random_state=42) -> Pipeline:
    """Team preprocessor for `task` followed by PCA (n_components=None keeps all)."""
    return Pipeline([
        ("prep", get_pipeline_for_task(task)),
        ("pca", PCA(n_components=n_components, random_state=random_state)),
    ])


def add_pca(model_pipeline: Pipeline, n_components, random_state=42) -> Pipeline:
    """Return a NEW pipeline with a "pca" step right after the "prep" step.

    The pipeline you pass in is not changed (we work on a clone of it).
    """
    steps = clone(model_pipeline).steps
    names = [name for name, _ in steps]
    if "prep" not in names:
        raise ValueError(f"Pipeline needs a 'prep' step to put PCA after; got steps {names}")
    i = names.index("prep") + 1
    pca = ("pca", PCA(n_components=n_components, random_state=random_state))
    return Pipeline(steps[:i] + [pca] + steps[i:])
