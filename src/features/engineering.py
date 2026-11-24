"""Reproducible feature engineering derived strictly from booking-time variables.

All derived features are computed row-wise without using target values
or statistics from future rows, preventing direct and indirect leakage.
"""

from __future__ import annotations

import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generate justified domain features available at booking time.

    Engineered features:
      * TotalNights : Total length of stay (weekend + week nights).
      * TotalGuests : Total party size (Adults + Children + Babies).
      * HasAgent    : Binary indicator (1 if booked via travel agent, 0 otherwise).
      * HasCompany  : Binary indicator (1 if associated with a corporate entity, 0 otherwise).
      * IsFamily    : Binary flag indicating presence of children or babies.
      * HasSpecialRequests : Binary indicator (1 if special requests > 0, 0 otherwise).
      * IsWeekendOnly      : Binary flag indicating a stay strictly across weekend nights.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.

    Returns
    -------
    pd.DataFrame
        New dataframe with engineered features appended.
    """
    result = df.copy()

    # Total stay length
    result["TotalNights"] = (
        result["StaysInWeekendNights"].fillna(0) + result["StaysInWeekNights"].fillna(0)
    ).astype("Int64")

    # Total party size
    children = result["Children"].fillna(0)
    adults = result["Adults"].fillna(0)
    babies = result["Babies"].fillna(0)
    result["TotalGuests"] = (adults + children + babies).astype("Int64")

    # Intermediary agency / corporate presence indicators
    result["HasAgent"] = result["Agent"].notna().astype(int)
    result["HasCompany"] = result["Company"].notna().astype(int)

    # Family indicator
    result["IsFamily"] = ((children > 0) | (babies > 0)).astype(int)

    # Special requests indicator
    requests = result["TotalOfSpecialRequests"].fillna(0)
    result["HasSpecialRequests"] = (requests > 0).astype(int)

    # Weekend-only stay indicator
    weekend = result["StaysInWeekendNights"].fillna(0)
    weekday = result["StaysInWeekNights"].fillna(0)
    result["IsWeekendOnly"] = ((weekend > 0) & (weekday == 0)).astype(int)

    return result
