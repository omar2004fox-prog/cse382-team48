"""Task-specific feature definitions and leakage-audited column sets.

Defines the exact predictor variables for Regression (ADR),
Classification (IsCanceled), and Clustering, strictly enforcing prediction
points and eliminating target / outcome leakage.

Leakage Audit Summary
---------------------
1. Forbidden Outcome Columns (Excluded from ALL tasks):
   * ReservationStatus : Directly encodes final outcome ('Canceled', 'Check-Out', 'No-Show').
   * ReservationStatusDate : Timestamp of status resolution (after cancellation / checkout).
   * AssignedRoomType : Decided at check-in, revealing late upgrades or room reassignment.
   * BookingChanges : Cumulative count updated up until check-in or cancellation.
   * RequiredCarParkingSpaces : Almost exclusively recorded upon physical car arrival at check-in.
   * Country : Often verified against passport only at check-in.

2. Target Exclusions:
   * ADR is excluded from Regression (it is the target).
   * IsCanceled is excluded from Regression and Clustering.

3. Valid Predictors:
   * Classification includes ADR because room rate is locked at booking confirmation time.
   * Clustering uses behavioral/booking profile features without any outcome labels.
"""

from __future__ import annotations

# ----------------------------------------------------------------------------
# 1. Regression Feature Set (Target: ADR)
# ----------------------------------------------------------------------------
REGRESSION_NUMERIC: list[str] = [
    "LeadTime",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "DaysInWaitingList",
    "TotalOfSpecialRequests",
    "TotalNights",
    "TotalGuests",
    "HasAgent",
    "HasCompany",
    "IsFamily",
    "HasSpecialRequests",
    "IsWeekendOnly",
]

REGRESSION_CATEGORICAL: list[str] = [
    "ArrivalDateMonth",
    "Meal",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "DepositType",
    "Agent",
    "CustomerType",
]

# ----------------------------------------------------------------------------
# 2. Classification Feature Set (Target: IsCanceled)
# ----------------------------------------------------------------------------
# Includes all regression features plus agreed ADR at booking confirmation.
CLASSIFICATION_NUMERIC: list[str] = [*REGRESSION_NUMERIC, "ADR"]
CLASSIFICATION_CATEGORICAL: list[str] = list(REGRESSION_CATEGORICAL)

# ----------------------------------------------------------------------------
# 3. Clustering Feature Set (Unsupervised Customer & Stay Profiles)
# ----------------------------------------------------------------------------
# Excludes any target or future outcome labels to discover natural customer segments.
CLUSTERING_NUMERIC: list[str] = [
    "LeadTime",
    "TotalNights",
    "TotalGuests",
    "ADR",
    "TotalOfSpecialRequests",
    "IsRepeatedGuest",
    "PreviousCancellations",
]

CLUSTERING_CATEGORICAL: list[str] = [
    "MarketSegment",
    "CustomerType",
    "Meal",
]

# ----------------------------------------------------------------------------
# Helper function
# ----------------------------------------------------------------------------
def get_feature_lists(task: str) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) for the specified task.

    Parameters
    ----------
    task : str
        One of 'regression', 'classification', or 'clustering'.

    Returns
    -------
    tuple[list[str], list[str]]
        Tuple containing numeric feature names and categorical feature names.
    """
    task_normalized = task.lower().strip()
    if task_normalized == "regression":
        return list(REGRESSION_NUMERIC), list(REGRESSION_CATEGORICAL)
    elif task_normalized == "classification":
        return list(CLASSIFICATION_NUMERIC), list(CLASSIFICATION_CATEGORICAL)
    elif task_normalized == "clustering":
        return list(CLUSTERING_NUMERIC), list(CLUSTERING_CATEGORICAL)
    else:
        raise ValueError(
            f"Unknown task '{task}'. Expected 'regression', 'classification', or 'clustering'."
        )
