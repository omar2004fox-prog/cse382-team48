"""Data cleaning and row-level filtering rules.

Applied prior to train/validation/test splitting to ensure valid observations
and eliminate duplicate-based data leakage.
"""

from __future__ import annotations

import pandas as pd


def clean_common(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Apply universal cleaning rules across all tasks.

    1. Remove exact duplicate rows:
       The dataset lacks unique booking IDs. 25,902 exact duplicate records exist.
       Retaining exact duplicates risks the identical booking appearing in both
       train and test splits, causing direct evaluation leakage.
    2. Remove zero-guest records:
       Bookings with Adults + Children + Babies == 0 (167 records) are logically
       invalid reservations that represent canceled place-holders or system testing.

    Parameters
    ----------
    df : pd.DataFrame
        Raw or loaded dataset.
    verbose : bool
        Whether to print row removal summaries.

    Returns
    -------
    pd.DataFrame
        Cleaned dataset copy.
    """
    initial_len = len(df)
    
    # 1. Drop exact duplicate rows
    deduped = df.drop_duplicates()
    n_duplicates = initial_len - len(deduped)
    
    # 2. Filter out zero-guest bookings
    children_filled = deduped["Children"].fillna(0)
    total_guests = deduped["Adults"] + children_filled + deduped["Babies"]
    valid_guests_mask = total_guests > 0
    n_zero_guests = int((~valid_guests_mask).sum())
    
    cleaned = deduped[valid_guests_mask].copy()
    
    if verbose:
        print("Universal cleaning summary:")
        print(f"  Initial rows:           {initial_len:,}")
        print(f"  Exact duplicates removed:{n_duplicates:,}")
        print(f"  Zero-guest rows removed: {n_zero_guests:,}")
        print(f"  Remaining rows:         {len(cleaned):,}")
        
    return cleaned


def clean_for_regression(df: pd.DataFrame, max_adr: float = 1000.0, verbose: bool = True) -> pd.DataFrame:
    """Apply task-specific row filters for ADR regression.

    1. ADR > 0: Exclude zero or negative daily rates (complimentary rooms,
       promotional zero-dollar entries, or accounting adjustments).
    2. Total stay > 0: Exclude bookings where weekend nights + week nights == 0.
    3. ADR <= max_adr: Exclude rogue extreme price outliers (such as ADR = 5,400 EUR),
       which heavily distort squared loss metrics (MSE/RMSE) without adding signal.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset after clean_common.
    max_adr : float
        Upper bound cap for realistic nightly room rate. Default is 1000.0 EUR.
    verbose : bool
        Whether to print removal summaries.

    Returns
    -------
    pd.DataFrame
        Cleaned regression dataset copy.
    """
    initial_len = len(df)
    
    nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    valid_adr = (df["ADR"] > 0) & (df["ADR"] <= max_adr)
    valid_nights = nights > 0
    keep_mask = valid_adr & valid_nights
    
    cleaned = df[keep_mask].copy()
    
    if verbose:
        print("Regression cleaning summary:")
        print(f"  Initial rows:           {initial_len:,}")
        print(f"  Invalid ADR / 0 nights: {(~keep_mask).sum():,}")
        print(f"  Remaining rows:         {len(cleaned):,}")
        
    return cleaned
