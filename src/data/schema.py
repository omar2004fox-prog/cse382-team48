"""Schema of the City Hotel (H2) booking-demand dataset.

Single source of truth for column names, their data types and their role in the
project. Other modules (loader, EDA, preprocessing, models) should import from
here instead of hard-coding column names.

Types
-----
int          whole numbers (stored as nullable ``Int64`` so missing values are allowed)
float        real numbers
categorical  text labels (stored as pandas ``category``)
date         calendar dates (stored as ``datetime64``)

Roles
-----
target       what we predict (ADR -> regression, IsCanceled -> classification)
numeric      numeric input feature
categorical  categorical input feature
id           identifier code (Agent, Company) - looks numeric but is a label
outcome      only known AFTER the booking is resolved -> leaks the target,
             must never be used as a model input
"""

from __future__ import annotations

from dataclasses import dataclass

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
INT, FLOAT, CATEGORICAL, DATE = "int", "float", "categorical", "date"
TARGET, NUMERIC, CAT_ROLE, ID, OUTCOME = "target", "numeric", "categorical", "id", "outcome"

TARGET_REGRESSION = "ADR"
TARGET_CLASSIFICATION = "IsCanceled"
TARGETS = [TARGET_REGRESSION, TARGET_CLASSIFICATION]

MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

EXPECTED_ROWS = 79_330
EXPECTED_COLS = 31
ARRIVAL_MIN = "2015-07-01"
ARRIVAL_MAX = "2017-08-31"

# Text values in the raw file that mean "missing".
MISSING_TOKENS = ["NULL", "NA", ""]


@dataclass(frozen=True)
class Column:
    name: str
    dtype: str   # int | float | categorical | date
    role: str    # target | numeric | categorical | id | outcome
    description: str


# ----------------------------------------------------------------------------
# The 31 source columns, in file order
# ----------------------------------------------------------------------------
COLUMNS: list[Column] = [
    Column("IsCanceled", INT, TARGET, "1 if the booking was canceled, else 0"),
    Column("LeadTime", INT, NUMERIC, "Days between booking date and arrival date"),
    Column("ArrivalDateYear", INT, NUMERIC, "Year of arrival"),
    Column("ArrivalDateMonth", CATEGORICAL, CAT_ROLE, "Month of arrival (January..December)"),
    Column("ArrivalDateWeekNumber", INT, NUMERIC, "ISO week number of arrival"),
    Column("ArrivalDateDayOfMonth", INT, NUMERIC, "Day of month of arrival"),
    Column("StaysInWeekendNights", INT, NUMERIC, "Weekend nights (Sat/Sun) booked"),
    Column("StaysInWeekNights", INT, NUMERIC, "Week nights (Mon-Fri) booked"),
    Column("Adults", INT, NUMERIC, "Number of adults"),
    Column("Children", INT, NUMERIC, "Number of children"),
    Column("Babies", INT, NUMERIC, "Number of babies"),
    Column("Meal", CATEGORICAL, CAT_ROLE, "Meal package (BB, HB, FB, SC/Undefined)"),
    Column("Country", CATEGORICAL, CAT_ROLE, "Country of origin (ISO 3166-1 alpha-3)"),
    Column("MarketSegment", CATEGORICAL, CAT_ROLE, "Market segment designation"),
    Column("DistributionChannel", CATEGORICAL, CAT_ROLE, "Booking distribution channel"),
    Column("IsRepeatedGuest", INT, CAT_ROLE, "1 if the guest has stayed before, else 0"),
    Column("PreviousCancellations", INT, NUMERIC, "Previous bookings canceled by the customer"),
    Column("PreviousBookingsNotCanceled", INT, NUMERIC, "Previous bookings not canceled"),
    Column("ReservedRoomType", CATEGORICAL, CAT_ROLE, "Room type code reserved"),
    Column("AssignedRoomType", CATEGORICAL, OUTCOME, "Room type actually assigned (set at check-in)"),
    Column("BookingChanges", INT, NUMERIC, "Changes made to the booking until check-in/cancellation"),
    Column("DepositType", CATEGORICAL, CAT_ROLE, "No Deposit / Non Refund / Refundable"),
    Column("Agent", CATEGORICAL, ID, "ID of the travel agency that made the booking"),
    Column("Company", CATEGORICAL, ID, "ID of the company that made/pays the booking"),
    Column("DaysInWaitingList", INT, NUMERIC, "Days on the waiting list before confirmation"),
    Column("CustomerType", CATEGORICAL, CAT_ROLE, "Contract / Group / Transient / Transient-Party"),
    Column("ADR", FLOAT, TARGET, "Average Daily Rate (EUR)"),
    Column("RequiredCarParkingSpaces", INT, NUMERIC, "Car parking spaces requested"),
    Column("TotalOfSpecialRequests", INT, NUMERIC, "Number of special requests"),
    Column("ReservationStatus", CATEGORICAL, OUTCOME, "Canceled / Check-Out / No-Show"),
    Column("ReservationStatusDate", DATE, OUTCOME, "Date the last status was set"),
]

COLUMN_NAMES: list[str] = [c.name for c in COLUMNS]
SCHEMA: dict[str, Column] = {c.name: c for c in COLUMNS}


def columns_by_type(dtype: str) -> list[str]:
    return [c.name for c in COLUMNS if c.dtype == dtype]


def columns_by_role(role: str) -> list[str]:
    return [c.name for c in COLUMNS if c.role == role]


INT_COLS = columns_by_type(INT)
FLOAT_COLS = columns_by_type(FLOAT)
CATEGORICAL_COLS = columns_by_type(CATEGORICAL)
DATE_COLS = columns_by_type(DATE)

NUMERIC_FEATURES = columns_by_role(NUMERIC)
CATEGORICAL_FEATURES = columns_by_role(CAT_ROLE)
ID_COLS = columns_by_role(ID)
OUTCOME_COLS = columns_by_role(OUTCOME)

assert len(COLUMNS) == EXPECTED_COLS, "schema must list all 31 source columns"
