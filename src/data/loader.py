"""Load and verify the City Hotel (H2) dataset.

What this module does:
  * downloads H2.csv into data/raw/ if it is not there yet
  * strips the padding spaces around text values (e.g. "HB       " -> "HB")
  * turns the text tokens "NULL" / "NA" into real missing values
  * sets the dtypes defined in src/data/schema.py
    (Agent and Company stay strings, because they are ID codes, not quantities)
  * verify() checks row/column counts, column names and the arrival-date range

What it deliberately does NOT do: drop rows, impute missing values, or encode
categories. That belongs to the preprocessing stage.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

from src.data import schema

DATA_URL = (
    "https://raw.githubusercontent.com/afaq-ahmad/"
    "Hotel-booking-demand-Case-Study/master/H2.csv"
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_PATH = RAW_DIR / "H2.csv"


def download(path: Path = RAW_PATH, url: str = DATA_URL) -> Path:
    """Download the CSV to ``path`` unless it already exists."""
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading H2.csv -> {path}")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)
    return path


def _clean_text(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace in every cell and turn missing tokens into NA."""
    df = df.apply(lambda s: s.str.strip())
    return df.mask(df.isin(schema.MISSING_TOKENS))


def _set_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    for col in schema.COLUMNS:
        s = df[col.name]
        if col.dtype == schema.INT:
            df[col.name] = pd.to_numeric(s).astype("Int64")
        elif col.dtype == schema.FLOAT:
            df[col.name] = pd.to_numeric(s).astype("float64")
        elif col.dtype == schema.DATE:
            df[col.name] = pd.to_datetime(s, format="%Y-%m-%d")
        elif col.role == schema.ID:
            df[col.name] = s.astype("string")   # IDs: keep as text labels
        elif col.name == "ArrivalDateMonth":
            df[col.name] = pd.Categorical(s, categories=schema.MONTH_ORDER, ordered=True)
        else:
            df[col.name] = s.astype("category")
    return df


def load(path: Path | str = RAW_PATH, download_if_missing: bool = True) -> pd.DataFrame:
    """Return the raw dataset with clean text and correct dtypes (no rows removed)."""
    path = Path(path)
    if download_if_missing:
        download(path)
    # Read everything as text first so we control exactly what counts as missing.
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = df.columns.str.strip()
    df = _clean_text(df)
    return _set_dtypes(df)


def arrival_date(df: pd.DataFrame) -> pd.Series:
    """Build the arrival date from its Year / Month / DayOfMonth parts."""
    month_num = df["ArrivalDateMonth"].cat.codes + 1
    return pd.to_datetime(
        {
            "year": df["ArrivalDateYear"].astype(int),
            "month": month_num.astype(int),
            "day": df["ArrivalDateDayOfMonth"].astype(int),
        },
        errors="coerce",
    ).rename("ArrivalDate")


def verify(df: pd.DataFrame) -> dict[str, dict]:
    """Run the integrity checks. Returns {check: {"passed": bool, "detail": str}}."""
    results: dict[str, dict] = {}

    def add(name: str, passed: bool, detail: str) -> None:
        results[name] = {"passed": bool(passed), "detail": detail}

    n_rows, n_cols = df.shape
    add("row_count", n_rows == schema.EXPECTED_ROWS,
        f"{n_rows:,} rows (expected {schema.EXPECTED_ROWS:,})")
    add("column_count", n_cols == schema.EXPECTED_COLS,
        f"{n_cols} columns (expected {schema.EXPECTED_COLS})")

    actual, expected = list(df.columns), schema.COLUMN_NAMES
    missing = [c for c in expected if c not in actual]
    extra = [c for c in actual if c not in expected]
    if actual == expected:
        detail = "all 31 names match, same order"
    elif not missing and not extra:
        detail = "same names, different order"
    else:
        detail = f"missing={missing} extra={extra}"
    add("column_names", not missing and not extra, detail)

    dates = arrival_date(df)
    lo, hi = pd.Timestamp(schema.ARRIVAL_MIN), pd.Timestamp(schema.ARRIVAL_MAX)
    n_invalid = int(dates.isna().sum())
    n_outside = int(((dates < lo) | (dates > hi)).sum())
    add("arrival_date_range",
        n_invalid == 0 and n_outside == 0,
        f"{dates.min():%Y-%m-%d} .. {dates.max():%Y-%m-%d} "
        f"(expected {schema.ARRIVAL_MIN} .. {schema.ARRIVAL_MAX}); "
        f"invalid={n_invalid}, outside={n_outside}")
    return results


def print_verification(results: dict[str, dict]) -> bool:
    """Pretty-print verify() output; return True if every check passed."""
    print("Data verification")
    for name, r in results.items():
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"  [{mark}] {name:<20} {r['detail']}")
    ok = all(r["passed"] for r in results.values())
    print("  -> all checks passed" if ok else "  -> SOME CHECKS FAILED")
    return ok
