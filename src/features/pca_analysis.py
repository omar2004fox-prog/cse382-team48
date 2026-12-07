"""How many PCA components should we keep? (Milestone 2)

For each supervised task:
  1. clean + engineer features exactly like the baselines, then split_data()
  2. fit the team preprocessor + a FULL PCA (all components) on X_train ONLY
     (the test split is thrown away here and never looked at)
  3. save the cumulative explained-variance plot and a one-row summary table
  4. recommend k = the smallest number of components that keeps >= 95% of the variance

Run:  python -m src.features.pca_analysis
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files without opening a window
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from src.data import loader
from src.data.split import split_data
from src.features.engineering import add_features
from src.features.pca import make_pca_pipeline
from src.preprocessing.cleaning import clean_common, clean_for_regression

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "outputs" / "pca"
TASKS = ["regression", "classification"]
TARGET_VARIANCE = 0.95          # the rule used to recommend k

# plot colors (one series -> no legend; text stays in neutral inks)
LINE_COLOR, TEXT_COLOR, MUTED_COLOR = "#257de0", "#191919", "#666666"


def prepare_data(df_raw: pd.DataFrame, task: str) -> pd.DataFrame:
    """Same cleaning + features the baselines use for this task."""
    df = clean_common(df_raw, verbose=False)
    if task == "regression":
        df = clean_for_regression(df, verbose=False)
    return add_features(df)


def components_for(cumulative: np.ndarray, level: float) -> int:
    """Smallest k whose cumulative explained variance is >= level."""
    # searchsorted gives the first 0-based position where cumulative >= level; +1 -> a count
    return int(np.searchsorted(cumulative, level) + 1)


def plot_cumulative_variance(cumulative, k90, k95, task, path) -> None:
    ks = np.arange(1, len(cumulative) + 1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks, cumulative, color=LINE_COLOR, linewidth=2)
    # Labels sit where the curve is not: 90% below-right of its point, 95% above-left.
    for level, k, offset, align in [(0.90, k90, (10, -18), "left"),
                                    (0.95, k95, (-10, 6), "right")]:
        ax.axhline(level, color=MUTED_COLOR, linestyle="--", linewidth=1)
        ax.plot(k, cumulative[k - 1], "o", color=LINE_COLOR, markersize=8,
                markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"{level:.0%} reached at k = {k}", (k, cumulative[k - 1]),
                    xytext=offset, textcoords="offset points", ha=align, color=TEXT_COLOR)
    ax.set_xlim(0, len(cumulative) + 1)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Number of principal components (k)", color=TEXT_COLOR)
    ax.set_ylabel("Cumulative explained variance", color=TEXT_COLOR)
    ax.set_title(f"PCA on the {task} features (train split only, "
                 f"{len(cumulative)} preprocessed columns)", color=TEXT_COLOR)
    ax.tick_params(colors=MUTED_COLOR)
    ax.grid(alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def analyze_pca(task: str, df: pd.DataFrame | None = None, out_dir=OUT_DIR,
                random_state: int = 42):
    """Fit prep + full PCA on X_train of `task`; save plot + summary; return (summary, model).

    df : raw dataset (as loader.load() returns it). None -> load H2.csv.
    """
    if df is None:
        df = loader.load()
    df = prepare_data(df, task)
    X_train, _, _, _ = split_data(df, task, random_state=random_state)   # test split unused

    model = make_pca_pipeline(task, n_components=None, random_state=random_state)
    model.fit(X_train)                                    # prep AND PCA see train rows only
    ratios = model["pca"].explained_variance_ratio_       # share of variance per component
    cumulative = np.cumsum(ratios)
    k90 = components_for(cumulative, 0.90)
    k95 = components_for(cumulative, TARGET_VARIANCE)

    n_first = min(10, len(ratios))
    summary = {
        "task": task,
        "n_train_rows": len(X_train),
        "n_raw_features": X_train.shape[1],
        "n_input_features": int(model["pca"].n_features_in_),   # columns PCA receives
        "components_90": k90,
        "components_95": k95,
        **{f"var_pc{i + 1}": float(ratios[i]) for i in range(n_first)},
        "cum_var_pc10": float(cumulative[n_first - 1]),
    }

    out_dir = Path(out_dir)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary]).round(4).to_csv(out_dir / "tables" / f"pca_{task}_summary.csv",
                                            index=False)
    plot_cumulative_variance(cumulative, k90, k95, task,
                             out_dir / "figures" / f"pca_explained_variance_{task}.png")

    n_in = summary["n_input_features"]
    print(f"\n[{task}] {len(X_train):,} train rows, {summary['n_raw_features']} raw features "
          f"-> {n_in} columns after preprocessing")
    print(f"  first 10 components explain {summary['cum_var_pc10']:.1%} of the variance")
    print(f"  90% needs k = {k90}, 95% needs k = {k95}")
    print(f"  Recommendation: n_components = {k95} (smallest k reaching {TARGET_VARIANCE:.0%}). "
          f"It keeps {cumulative[k95 - 1]:.1%} of the variance with {k95} of {n_in} columns "
          f"({1 - k95 / n_in:.0%} fewer). Check it against the CV score before using it.")
    return summary, model


def main() -> None:
    df_raw = loader.load()            # load once, reuse for both tasks
    for task in TASKS:
        analyze_pca(task, df=df_raw)
    print(f"\nSaved tables and figures -> {OUT_DIR}")


if __name__ == "__main__":
    main()
