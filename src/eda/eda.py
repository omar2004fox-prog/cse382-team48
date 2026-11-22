"""Exploratory Data Analysis for the City Hotel (H2) dataset.

run_eda(df, out_dir) writes CSV tables to <out_dir>/tables/ and PNG figures to
<out_dir>/figures/. It only *describes* the data - it never changes it.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no GUI needed: we only save files
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import schema  # noqa: E402
from src.data.loader import arrival_date  # noqa: E402

# ----------------------------------------------------------------------------
# Plot style (one consistent look for every figure)
# ----------------------------------------------------------------------------
BLUE, ORANGE = "#2a78d6", "#eb6834"          # series 1 / series 2
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.frameon": False, "legend.fontsize": 8, "font.size": 9,
    "figure.dpi": 110, "savefig.dpi": 130, "savefig.bbox": "tight",
})

RARE_SHARE = 0.01          # a level is "rare" if it covers < 1% of rows
EXTREME_IQR_K = 3.0        # "extreme" ADR = beyond Q3 + 3*IQR
TARGET_C, TARGET_R = schema.TARGET_CLASSIFICATION, schema.TARGET_REGRESSION


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _numeric_cols() -> list[str]:
    return schema.INT_COLS + schema.FLOAT_COLS


def _as_float(s: pd.Series) -> pd.Series:
    return s.astype("float64")


def _iqr_bounds(s: pd.Series, k: float = 1.5) -> tuple[float, float]:
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def _ordered_levels(s: pd.Series) -> list:
    """Month order for months, otherwise most frequent first."""
    if isinstance(s.dtype, pd.CategoricalDtype) and s.cat.ordered:
        return [c for c in s.cat.categories if (s == c).any()]
    return s.value_counts().index.tolist()


def _grid(n: int, ncols: int = 4, w: float = 3.6, h: float = 2.8):
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes[:n]


def _rate_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    g = df.groupby(df[col].astype("object"), dropna=False, observed=True)
    out = pd.DataFrame({
        "n": g.size(),
        "cancel_rate": g[TARGET_C].mean().astype(float),
        "mean_adr": g[TARGET_R].mean(),
        "median_adr": g[TARGET_R].median(),
    })
    out["pct"] = out["n"] / len(df) * 100
    out.index = out.index.map(lambda v: "<missing>" if pd.isna(v) else str(v))
    return out


class _Writer:
    """Keeps track of where tables and figures go and what was written."""

    def __init__(self, out_dir: Path):
        self.tables = Path(out_dir) / "tables"
        self.figures = Path(out_dir) / "figures"
        self.tables.mkdir(parents=True, exist_ok=True)
        self.figures.mkdir(parents=True, exist_ok=True)
        self.written: list[Path] = []

    def table(self, df: pd.DataFrame, name: str, index: bool = False) -> pd.DataFrame:
        path = self.tables / f"{name}.csv"
        df.to_csv(path, index=index, float_format="%.4f")
        self.written.append(path)
        return df

    def figure(self, fig, name: str) -> None:
        path = self.figures / f"{name}.png"
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        self.written.append(path)


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def column_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Column types (schema + pandas) and missing values."""
    rows = []
    for c in schema.COLUMNS:
        s = df[c.name]
        n_miss = int(s.isna().sum())
        rows.append({
            "column": c.name, "schema_type": c.dtype, "pandas_dtype": str(s.dtype),
            "role": c.role, "n_unique": int(s.nunique(dropna=True)),
            "n_missing": n_miss, "pct_missing": n_miss / len(df) * 100,
            "description": c.description,
        })
    return pd.DataFrame(rows)


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive stats + skewness + IQR (1.5x) outlier counts."""
    rows = []
    for col in _numeric_cols():
        s = _as_float(df[col]).dropna()
        lo, hi = _iqr_bounds(s)
        n_out = int(((s < lo) | (s > hi)).sum())
        rows.append({
            "column": col, "role": schema.SCHEMA[col].role, "count": len(s),
            "missing": int(df[col].isna().sum()), "mean": s.mean(), "std": s.std(),
            "min": s.min(), "q1": s.quantile(0.25), "median": s.median(),
            "q3": s.quantile(0.75), "max": s.max(), "skew": s.skew(),
            "pct_zero": (s == 0).mean() * 100,
            "iqr_lower": lo, "iqr_upper": hi,
            "n_iqr_outliers": n_out, "pct_iqr_outliers": n_out / len(s) * 100,
        })
    return pd.DataFrame(rows)


def categorical_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Cardinality, most common level and rare levels (< 1% of rows)."""
    cols = schema.CATEGORICAL_COLS + ["IsRepeatedGuest"]
    rows = []
    for col in cols:
        s = df[col].astype("object")
        vc = s.value_counts(dropna=True)
        share = vc / len(df)
        rare = share[share < RARE_SHARE]
        rows.append({
            "column": col, "role": schema.SCHEMA[col].role,
            "n_unique": int(vc.size), "n_missing": int(s.isna().sum()),
            "top_level": vc.index[0], "top_pct": share.iloc[0] * 100,
            "n_rare_levels": int(rare.size),
            "pct_rows_in_rare_levels": rare.sum() * 100,
            "rare_levels": "; ".join(f"{k} ({v})" for k, v in vc[rare.index].head(25).items())
                           + (" ..." if rare.size > 25 else ""),
        })
    return pd.DataFrame(rows)


def duplicate_summary(df: pd.DataFrame) -> pd.DataFrame:
    dup = df.duplicated(keep="first")
    any_dup = df.duplicated(keep=False)
    rows = [
        ("total_rows", len(df)),
        ("duplicate_rows_extra_copies", int(dup.sum())),
        ("pct_duplicate_rows", dup.mean() * 100),
        ("rows_involved_in_duplication", int(any_dup.sum())),
        ("unique_rows", int((~dup).sum())),
        ("cancel_rate_all_rows", df[TARGET_C].mean()),
        ("cancel_rate_duplicate_copies", df.loc[dup, TARGET_C].mean()),
        ("cancel_rate_unique_rows", df.loc[~dup, TARGET_C].mean()),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def unusual_values(df: pd.DataFrame) -> pd.DataFrame:
    adr = df[TARGET_R]
    _, adr_hi = _iqr_bounds(adr.dropna(), k=EXTREME_IQR_K)
    guests = df[["Adults", "Children", "Babies"]].fillna(0).sum(axis=1)
    nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    checks = {
        "ADR < 0": (adr < 0, "negative price - data error"),
        "ADR = 0": (adr == 0, "free stays (e.g. Complementary segment)"),
        f"ADR extreme (> Q3+{EXTREME_IQR_K:g}*IQR = {adr_hi:.1f})": (adr > adr_hi, "very high price"),
        "ADR > 1000": (adr > 1000, "almost certainly a typo"),
        "zero guests (Adults+Children+Babies = 0)": (guests == 0, "booking for nobody"),
        "no adults but children/babies > 0": ((df["Adults"] == 0) & (guests > 0), "children-only booking"),
        "zero nights (weekend + week nights = 0)": (nights == 0, "day use or error"),
        "AssignedRoomType != ReservedRoomType": (
            df["AssignedRoomType"].astype(str) != df["ReservedRoomType"].astype(str),
            "room changed at check-in (post-booking info)"),
        "MarketSegment = Undefined": (df["MarketSegment"] == "Undefined", "unknown label"),
        "DistributionChannel = Undefined": (df["DistributionChannel"] == "Undefined", "unknown label"),
        "Children missing": (df["Children"].isna(), "'NA' in the raw file"),
        "Country missing": (df["Country"].isna(), "'NULL' in the raw file"),
    }
    rows = []
    for name, (mask, note) in checks.items():
        mask = mask.fillna(False).astype(bool)
        n = int(mask.sum())
        rows.append({
            "check": name, "n": n, "pct": n / len(df) * 100,
            "cancel_rate_in_group": df.loc[mask, TARGET_C].mean() if n else np.nan,
            "mean_adr_in_group": df.loc[mask, TARGET_R].mean() if n else np.nan,
            "note": note,
        })
    return pd.DataFrame(rows)


def category_target_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Cancellation rate and ADR for every level of every categorical feature."""
    parts = []
    for col in schema.CATEGORICAL_FEATURES:
        t = _rate_table(df, col).reset_index(names="level")
        t.insert(0, "column", col)
        parts.append(t)
    out = pd.concat(parts, ignore_index=True)
    return out[["column", "level", "n", "pct", "cancel_rate", "mean_adr", "median_adr"]]


def _status_delta_days(df: pd.DataFrame) -> pd.Series:
    return (df["ReservationStatusDate"] - arrival_date(df)).dt.days


def leakage_evidence(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Show which columns encode (or are set after) the booking outcome."""
    crosstab = pd.crosstab(df["ReservationStatus"].astype(str), df[TARGET_C],
                           margins=True, margins_name="Total")
    crosstab.columns = [f"IsCanceled={c}" if c != "Total" else c for c in crosstab.columns]

    rows = []

    def add(evidence, group, mask, note=""):
        mask = mask.fillna(False).astype(bool)
        rows.append({"evidence": evidence, "group": group, "n": int(mask.sum()),
                     "cancel_rate": df.loc[mask, TARGET_C].mean() if mask.any() else np.nan,
                     "note": note})

    # 1. ReservationStatus is a re-labelling of the target
    for lvl in _ordered_levels(df["ReservationStatus"]):
        add("ReservationStatus", lvl, df["ReservationStatus"] == lvl,
            "perfectly separates IsCanceled -> outcome, not a feature")

    # 2. ReservationStatusDate relative to arrival
    delta = _status_delta_days(df)
    nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    add("ReservationStatusDate - arrival", "status date before arrival (< 0 days)", delta < 0,
        "only cancellations get a status before arrival")
    add("ReservationStatusDate - arrival", "status date on/after arrival (>= 0 days)", delta >= 0)
    checkout = df["ReservationStatus"] == "Check-Out"
    add("ReservationStatusDate - arrival", "Check-Out and status date = arrival + nights",
        checkout & (delta == nights), "status date is the check-out date -> known only after stay")

    # 3. AssignedRoomType decided at check-in
    same = df["AssignedRoomType"].astype(str) == df["ReservedRoomType"].astype(str)
    add("AssignedRoomType", "assigned == reserved", same)
    add("AssignedRoomType", "assigned != reserved", ~same,
        "room changes happen at check-in, so they almost never occur for cancellations")

    # 4. BookingChanges counted until check-in OR cancellation
    bc = _as_float(df["BookingChanges"])
    for label, m in [("0", bc == 0), ("1", bc == 1), ("2", bc == 2), ("3+", bc >= 3)]:
        add("BookingChanges", label, m, "value is updated until check-in/cancellation -> may leak")

    # 5. DepositType
    for lvl in _ordered_levels(df["DepositType"]):
        add("DepositType", lvl, df["DepositType"] == lvl,
            "Non Refund cancel rate is suspiciously high - check timing / data quality")

    return crosstab, pd.DataFrame(rows)


def monthly_trends(df: pd.DataFrame) -> pd.DataFrame:
    period = arrival_date(df).dt.to_period("M")
    g = df.groupby(period)
    out = pd.DataFrame({
        "bookings": g.size(),
        "cancel_rate": g[TARGET_C].mean().astype(float),
        "mean_adr_all": g[TARGET_R].mean(),
        "mean_adr_not_canceled": df[df[TARGET_C] == 0].groupby(period[df[TARGET_C] == 0])[TARGET_R].mean(),
    })
    out.index = out.index.astype(str)
    return out.rename_axis("arrival_month").reset_index()


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def plot_missing(df: pd.DataFrame, w: _Writer) -> None:
    pct = (df.isna().mean() * 100).sort_values()
    pct = pct[pct > 0]
    fig, ax = plt.subplots(figsize=(7, 0.5 * max(len(pct), 2) + 1))
    ax.barh(pct.index, pct.values, color=BLUE, height=0.6)
    for y, v in enumerate(pct.values):
        ax.text(v + 0.8, y, f"{v:.2f}%  ({int(v / 100 * len(df)):,})", va="center", color=INK, fontsize=8)
    ax.set_xlim(0, 110)
    ax.set_xlabel("% of rows missing")
    ax.set_title(f"Missing values ({len(pct)} of {df.shape[1]} columns have any)")
    ax.grid(axis="y", visible=False)
    w.figure(fig, "missing_values")


def plot_targets(df: pd.DataFrame, w: _Writer) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    adr = df[TARGET_R].dropna()
    axes[0].hist(adr, bins=100, color=BLUE)
    axes[0].set_title("ADR (regression target) - full range")
    axes[0].set_xlabel("ADR (EUR)"); axes[0].set_ylabel("bookings")
    clip = adr[adr.between(0, adr.quantile(0.995))]
    axes[1].hist(clip, bins=60, color=BLUE)
    axes[1].axvline(adr.mean(), color=INK, lw=1.5, ls="--", label=f"mean {adr.mean():.1f}")
    axes[1].axvline(adr.median(), color=INK_2, lw=1.5, ls=":", label=f"median {adr.median():.1f}")
    axes[1].set_title("ADR - 0 to 99.5th percentile"); axes[1].set_xlabel("ADR (EUR)")
    axes[1].legend()
    vc = df[TARGET_C].value_counts().sort_index()
    bars = axes[2].bar(["Not canceled (0)", "Canceled (1)"], vc.values, color=[BLUE, ORANGE], width=0.55)
    for b, v in zip(bars, vc.values):
        axes[2].text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v / len(df):.1%})",
                     ha="center", va="bottom", color=INK, fontsize=8)
    axes[2].set_ylim(0, vc.max() * 1.2)
    axes[2].set_title("IsCanceled (classification target)")
    axes[2].grid(axis="x", visible=False)
    w.figure(fig, "target_distributions")


def _hist_cols() -> list[str]:
    return schema.NUMERIC_FEATURES + [TARGET_R]


def plot_histograms(df: pd.DataFrame, w: _Writer) -> None:
    cols = _hist_cols()
    fig, axes = _grid(len(cols))
    for ax, col in zip(axes, cols):
        s = _as_float(df[col]).dropna()
        bins = int(min(50, max(s.nunique(), 2)))
        ax.hist(s, bins=bins, color=BLUE)
        ax.set_title(f"{col}  (skew {s.skew():.2f})", fontsize=9)
    fig.suptitle("Numeric variables - histograms", fontweight="bold")
    w.figure(fig, "numeric_histograms")


def plot_boxplots(df: pd.DataFrame, w: _Writer) -> None:
    cols = _hist_cols()
    fig, axes = _grid(len(cols), h=1.9)
    for ax, col in zip(axes, cols):
        s = _as_float(df[col]).dropna()
        ax.boxplot(s, vert=False, widths=0.5, patch_artist=True,
                   boxprops=dict(facecolor="#d6e6f9", edgecolor=BLUE),
                   medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=BLUE),
                   capprops=dict(color=BLUE),
                   flierprops=dict(marker="o", markersize=2.5, markerfacecolor=ORANGE,
                                   markeredgecolor="none", alpha=0.4))
        lo, hi = _iqr_bounds(s)
        pct = ((s < lo) | (s > hi)).mean() * 100
        ax.set_title(f"{col}  ({pct:.1f}% IQR outliers)", fontsize=9)
        ax.set_yticks([])
    fig.suptitle("Numeric variables - boxplots (orange dots = beyond 1.5*IQR)", fontweight="bold")
    w.figure(fig, "numeric_boxplots")


def plot_skewed_log(df: pd.DataFrame, w: _Writer, top: int = 6) -> None:
    # Only near-continuous columns: for 0/1/2-style counts a log transform changes little.
    skews = {c: _as_float(df[c]).skew() for c in _hist_cols() if df[c].nunique() >= 15}
    cols = [c for c, sk in sorted(skews.items(), key=lambda kv: -abs(kv[1])) if abs(sk) > 1][:top]
    if TARGET_R not in cols:
        cols = cols[: top - 1] + [TARGET_R]
    fig, axes = plt.subplots(len(cols), 2, figsize=(10, 2.3 * len(cols)))
    axes = np.atleast_2d(axes)
    for (a_raw, a_log), col in zip(axes, cols):
        s = _as_float(df[col]).dropna()
        logged = np.log1p(s.clip(lower=0))
        a_raw.hist(s, bins=50, color=BLUE)
        a_raw.set_title(f"{col} - raw (skew {s.skew():.2f})", fontsize=9)
        a_log.hist(logged, bins=50, color=ORANGE)
        a_log.set_title(f"{col} - log1p (skew {logged.skew():.2f})", fontsize=9)
    fig.suptitle("Most skewed variables: raw vs log1p", fontweight="bold")
    w.figure(fig, "skewed_raw_vs_log")


def _cat_plot_cols() -> list[str]:
    return [c for c in schema.CATEGORICAL_FEATURES if c != "Country"] + ["AssignedRoomType"]


def plot_categorical_counts(df: pd.DataFrame, w: _Writer) -> None:
    cols = _cat_plot_cols()
    fig, axes = _grid(len(cols), ncols=3, w=4.4, h=3.2)
    for ax, col in zip(axes, cols):
        s = df[col]
        levels = _ordered_levels(s)
        counts = s.astype("object").value_counts().reindex(levels)
        ax.barh([str(x) for x in levels][::-1], counts.values[::-1], color=BLUE, height=0.65)
        ax.set_title(col, fontsize=9)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Categorical variables - counts", fontweight="bold")
    w.figure(fig, "categorical_counts")


def plot_top_countries(df: pd.DataFrame, w: _Writer, top: int = 15) -> None:
    t = _rate_table(df, "Country").sort_values("n", ascending=False).head(top)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    y = t.index[::-1]
    axes[0].barh(y, t["n"][::-1], color=BLUE, height=0.65)
    axes[0].set_title(f"Top {top} countries - bookings")
    axes[0].set_xlabel("bookings")
    axes[1].barh(y, t["cancel_rate"][::-1] * 100, color=ORANGE, height=0.65)
    axes[1].axvline(df[TARGET_C].mean() * 100, color=INK, ls="--", lw=1, label="overall")
    axes[1].set_title("Cancellation rate"); axes[1].set_xlabel("% canceled")
    axes[1].legend(loc="lower right")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    share = t["n"].sum() / len(df)
    fig.suptitle(f"Top {top} of {df['Country'].nunique()} countries cover {share:.1%} of bookings",
                 fontweight="bold")
    w.figure(fig, "top_countries")


def plot_cancel_rate_by_category(df: pd.DataFrame, w: _Writer) -> None:
    cols = _cat_plot_cols()
    overall = df[TARGET_C].mean() * 100
    fig, axes = _grid(len(cols), ncols=3, w=4.4, h=3.2)
    for ax, col in zip(axes, cols):
        t = _rate_table(df, col)
        levels = [str(x) for x in _ordered_levels(df[col])]
        t = t.reindex(levels)
        ax.barh(levels[::-1], t["cancel_rate"].values[::-1] * 100, color=ORANGE, height=0.65)
        ax.axvline(overall, color=INK, ls="--", lw=1)
        ax.set_xlim(0, 105)
        ax.set_title(col, fontsize=9)
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Cancellation rate (%) by category - dashed line = overall {overall:.1f}%",
                 fontweight="bold")
    w.figure(fig, "cancellation_rate_by_category")


def _adr_box(df: pd.DataFrame, col: str, w: _Writer, name: str, title: str) -> None:
    levels = _ordered_levels(df[col])
    data = [df.loc[df[col] == lvl, TARGET_R].dropna().values for lvl in levels]
    fig, ax = plt.subplots(figsize=(max(7, 0.75 * len(levels) + 2), 4.2))
    ax.boxplot(data, widths=0.55, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#d6e6f9", edgecolor=BLUE),
               medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=BLUE),
               capprops=dict(color=BLUE))
    ax.plot(range(1, len(levels) + 1), [d.mean() if len(d) else np.nan for d in data],
            "o", color=ORANGE, markersize=6, label="mean")
    ax.set_xticks(range(1, len(levels) + 1))
    ax.set_xticklabels([f"{l}\n(n={len(d):,})" for l, d in zip(levels, data)],
                       rotation=0 if len(levels) <= 8 else 45, fontsize=7)
    ax.set_ylabel("ADR (EUR)")
    ax.set_title(title + "  (boxes without outliers)")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    w.figure(fig, name)


def plot_spearman(df: pd.DataFrame, w: _Writer) -> pd.DataFrame:
    cols = _numeric_cols()
    corr = df[cols].astype("float64").corr(method="spearman")
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90)
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.iat[i, j]
            if i != j and abs(v) >= 0.1:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if abs(v) > 0.6 else INK)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman rho")
    ax.set_title("Spearman correlation - numeric columns (|rho| >= 0.10 labelled)")
    w.figure(fig, "spearman_correlation")
    return corr


def plot_monthly_trends(trends: pd.DataFrame, w: _Writer) -> None:
    x = np.arange(len(trends))
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    axes[0].bar(x, trends["bookings"], color=BLUE, width=0.75)
    axes[0].set_title("Bookings per arrival month"); axes[0].set_ylabel("bookings")
    axes[1].plot(x, trends["cancel_rate"] * 100, color=ORANGE, lw=2, marker="o", markersize=4)
    axes[1].set_title("Cancellation rate"); axes[1].set_ylabel("% canceled")
    axes[2].plot(x, trends["mean_adr_all"], color=BLUE, lw=2, marker="o", markersize=4,
                 label="all bookings")
    axes[2].plot(x, trends["mean_adr_not_canceled"], color=ORANGE, lw=2, marker="o",
                 markersize=4, label="not canceled")
    axes[2].set_title("Mean ADR"); axes[2].set_ylabel("EUR"); axes[2].legend()
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(trends["arrival_month"], rotation=90)
    for ax in axes:
        ax.grid(axis="x", visible=False)
    w.figure(fig, "monthly_trends")


def plot_leakage(df: pd.DataFrame, evidence: pd.DataFrame, w: _Writer) -> None:
    overall = df[TARGET_C].mean() * 100
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.ravel()

    def bars(ax, key, title):
        t = evidence[evidence["evidence"] == key]
        rates = t["cancel_rate"].values * 100
        b = ax.bar(t["group"], rates, color=ORANGE, width=0.6)
        for rect, r, n in zip(b, rates, t["n"]):
            ax.text(rect.get_x() + rect.get_width() / 2, r + 1.5, f"{r:.1f}%\nn={n:,}",
                    ha="center", va="bottom", fontsize=7, color=INK)
        ax.axhline(overall, color=INK, ls="--", lw=1)
        ax.set_ylim(0, 125); ax.set_ylabel("% canceled"); ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="x", visible=False)

    bars(axes[0], "ReservationStatus", "ReservationStatus = the target in disguise")

    delta = _status_delta_days(df)
    rng = (-400, 30)
    for val, color, label in [(0, BLUE, "not canceled"), (1, ORANGE, "canceled")]:
        d = delta[df[TARGET_C] == val].clip(*rng)
        axes[1].hist(d, bins=86, range=rng, color=color, alpha=0.75, label=label)
    axes[1].axvline(0, color=INK, lw=1)
    axes[1].set_yscale("log")
    axes[1].set_title("ReservationStatusDate - arrival date (days)", fontsize=10)
    axes[1].set_xlabel("days (clipped to [-400, 30])"); axes[1].set_ylabel("bookings (log)")
    axes[1].legend()

    bars(axes[2], "AssignedRoomType", "Assigned vs reserved room")
    bars(axes[3], "BookingChanges", "BookingChanges")
    bars(axes[4], "DepositType", "DepositType")

    axes[5].axis("off")
    axes[5].text(0, 0.95,
                 "Dashed line = overall cancellation rate.\n\n"
                 "ReservationStatus / ReservationStatusDate are\n"
                 "recorded after the outcome -> must be dropped.\n\n"
                 "AssignedRoomType and BookingChanges are\n"
                 "updated until check-in / cancellation ->\n"
                 "information from the future for a prediction\n"
                 "made at booking time.\n\n"
                 "DepositType = Non Refund is almost always\n"
                 "canceled - suspicious, discuss with preprocessing.",
                 va="top", fontsize=9, color=INK_2)
    fig.suptitle("Leakage evidence", fontweight="bold")
    w.figure(fig, "leakage_evidence")


def plot_duplicates(df: pd.DataFrame, w: _Writer) -> None:
    dup = df.duplicated(keep="first")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    vals = [int((~dup).sum()), int(dup.sum())]
    b = axes[0].bar(["unique rows", "duplicate copies"], vals, color=[BLUE, ORANGE], width=0.55)
    for rect, v in zip(b, vals):
        axes[0].text(rect.get_x() + rect.get_width() / 2, v, f"{v:,}\n({v / len(df):.1%})",
                     ha="center", va="bottom", fontsize=8, color=INK)
    axes[0].set_ylim(0, max(vals) * 1.2)
    axes[0].set_title("Exact duplicate rows (all 31 columns equal)")
    axes[0].grid(axis="x", visible=False)

    share = (dup.groupby(df["MarketSegment"].astype("object")).mean() * 100).sort_values()
    axes[1].barh(share.index, share.values, color=ORANGE, height=0.6)
    axes[1].set_xlabel("% of segment rows that are duplicate copies")
    axes[1].set_title("Duplicate share by MarketSegment")
    axes[1].grid(axis="y", visible=False)
    w.figure(fig, "duplicates")


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------
def run_eda(df: pd.DataFrame, out_dir: Path | str = "outputs/eda") -> list[Path]:
    """Write every EDA table and figure. Returns the list of written files."""
    w = _Writer(Path(out_dir))

    # Tables
    w.table(column_overview(df), "column_overview")
    w.table(numeric_summary(df), "numeric_summary")
    w.table(categorical_summary(df), "categorical_summary")
    w.table(duplicate_summary(df), "duplicates")
    w.table(unusual_values(df), "unusual_values")
    w.table(category_target_summary(df), "category_target_summary")
    crosstab, evidence = leakage_evidence(df)
    w.table(crosstab, "leakage_reservation_status_vs_iscanceled", index=True)
    w.table(evidence, "leakage_evidence")
    trends = w.table(monthly_trends(df), "monthly_trends")

    # Figures
    plot_missing(df, w)
    plot_targets(df, w)
    plot_histograms(df, w)
    plot_boxplots(df, w)
    plot_skewed_log(df, w)
    plot_categorical_counts(df, w)
    plot_top_countries(df, w)
    plot_cancel_rate_by_category(df, w)
    _adr_box(df, "ArrivalDateMonth", w, "adr_by_month", "ADR by arrival month")
    _adr_box(df, "ReservedRoomType", w, "adr_by_room_type", "ADR by reserved room type")
    _adr_box(df, "MarketSegment", w, "adr_by_market_segment", "ADR by market segment")
    corr = plot_spearman(df, w)
    w.table(corr, "spearman_correlation", index=True)
    plot_monthly_trends(trends, w)
    plot_leakage(df, evidence, w)
    plot_duplicates(df, w)
    return w.written
