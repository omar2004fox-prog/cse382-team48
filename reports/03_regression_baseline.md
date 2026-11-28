# Section 3: Regression Baseline (Linear Regression, ADR)

**Author:** Karim Magdy (`karimmagdykimo-99`)
**Task:** Regression baseline for Milestone 1
**Code:** `src/regression/linear_baseline.py`
**Run:** `python main.py regress --model linear`

---

## 1. Goal

Predict the **Average Daily Rate (ADR)** of a booking in EUR. For Milestone 1
we run one untuned model (Linear Regression with default settings) and report
first results. The other models, tuning, PCA and the final test evaluation come
in Milestone 2.

## 2. Prediction point

We predict ADR **at the moment the booking is confirmed**, the same point used
for the classification and clustering tasks. Only information known then can be
used. Anything that happens later (changes, check-in, cancellation) is not
allowed.

## 3. Features used

We reuse the regression feature set from `src/features/feature_sets.py` (we did
not change it): **20 numeric + 8 categorical** columns, which become **69
columns** after the team preprocessor.

| Group | Columns |
|---|---|
| Stay / party | StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies, TotalNights, TotalGuests, IsFamily, IsWeekendOnly |
| Timing | LeadTime, ArrivalDateWeekNumber, ArrivalDateDayOfMonth, ArrivalDateMonth |
| Guest history | IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled |
| Sales channel | MarketSegment, DistributionChannel, Agent, HasAgent, HasCompany, CustomerType |
| Product | Meal, ReservedRoomType, DepositType |
| Other | DaysInWaitingList, TotalOfSpecialRequests, HasSpecialRequests |

## 4. Leakage check for regression

| Column | Used? | Reason |
|---|---|---|
| ADR | No | this is the target |
| IsCanceled, ReservationStatus, ReservationStatusDate | No | the final outcome, known only at the end |
| AssignedRoomType | No | decided at check-in; upgrades change the price paid |
| BookingChanges | No | keeps counting until check-in or cancellation, and changes can change the rate |
| RequiredCarParkingSpaces | No | mostly filled when the guest arrives |
| Country | No | often corrected at check-in (team decision) |
| Company | No (only `HasCompany`) | ID code with too many values |
| ReservedRoomType | Yes | the room the guest asked for at booking time, not the room they got |

Other leakage points we took care of:

- The cleaning rules were applied **before** the split, and they only use the
  row itself (ADR > 0, ADR <= 1000, nights > 0), never statistics from other
  rows.
- Exact duplicates were removed first, so the same booking cannot be in both
  train and test.
- The preprocessor (median, scaler, one-hot categories) sits **inside the
  sklearn Pipeline**, so inside cross-validation it is re-fitted on the training
  folds only.
- The **test split is not touched** in this milestone. All numbers below come
  from cross-validation on the train split. (`--eval-test` exists for the final
  evaluation, but it is off by default.)

## 5. Data and split

- 79,330 rows, then **52,320** after the universal cleaning and the regression
  cleaning (duplicates, zero guests, ADR <= 0 or > 1000, zero nights)
- same 80/20 split as the team (`random_state=42`)
  - train: **41,856** rows (CV and model fitting)
  - test: **10,464** rows (not used yet)
- validation strategy: **5-fold cross-validation** on the train split
  (`KFold`, shuffled, seed 42, from `src/data/split.py`)

## 6. Preprocessing

Same pipeline as the rest of the team (`src/preprocessing/pipeline.py`):

- numeric: fill missing with the median, then `StandardScaler`
- categorical: fill missing with "None", then one-hot (categories under 1% are
  grouped together; unseen categories at inference time are handled)

The preprocessor and the model are one sklearn `Pipeline`, saved to
`artifacts/linear_regression_baseline.pkl`, so new bookings get exactly the same
steps.

## 7. Models

| Model | Settings | Why |
|---|---|---|
| Mean predictor (`DummyRegressor`) | always predicts the train mean | the floor: any real model must beat it |
| **Linear Regression** | sklearn defaults, no tuning | the baseline model required by the project |

## 8. Results

Metrics (lower is better for MAE / MSE / RMSE, higher for R²), mean ± std over
the 5 validation folds:

| Model | MAE (EUR) | RMSE (EUR) | R² |
|---|---|---|---|
| Mean predictor | 30.56 ± 0.22 | 39.47 ± 0.55 | -0.000 ± 0.001 |
| **Linear Regression (baseline)** | **15.76 ± 0.16** | **22.16 ± 0.29** | **0.685 ± 0.004** |

Full tables (with MSE and per-fold values): `outputs/regression/tables/baseline_metrics.csv`
and `cv_folds.csv`.

Fit on all train rows: MAE 15.73, RMSE 22.11, R² 0.686. This is almost the same
as the validation score, so the model is **not overfitting** (a linear model
with 69 columns is too simple to memorize 41k rows).

Interpretation:

- The linear model explains about **69% of the variance** of ADR and cuts the
  average error from 30.6 EUR to 15.8 EUR (about half).
- The folds are very similar (R² from 0.678 to 0.689), so the result is stable.
- The RMSE (22.2) is clearly larger than the MAE (15.8). A few bookings have
  large errors, and squared error punishes them more.

## 9. Error analysis

Figures in `outputs/regression/figures/` (predictions are **out-of-fold**, i.e.
each row is predicted by a model that did not see it):

- `pred_vs_actual.png`: points follow the diagonal, but expensive bookings
  (above ~200 EUR) are **under-predicted**, and the model also over-predicts a
  few very cheap bookings (ADR near 0-20 EUR, probably special / discounted
  rates).
- `residuals.png`: errors are centered on 0 and roughly symmetric. The spread
  grows a little for higher predicted prices (the error is not the same size
  everywhere), which suggests ADR is better modelled in relative terms.
- `coefficients.png` and `coefficients.csv`: see the warning below.

**Warning about the coefficients.** `ArrivalDateMonth` (one-hot) and
`ArrivalDateWeekNumber` carry almost the same seasonal information, so the
linear model gives them very large coefficients of opposite sign that cancel
each other (for example January -322 and week number -170). **Individual
coefficients are therefore not reliable for interpretation**, but the
predictions are not affected. Read the seasonal columns as one group.
Among the other numeric columns, the signs make business sense: ADR goes up
with more adults / guests / families (about +3 EUR per standard deviation) and
goes down with longer lead times (about -8 EUR per standard deviation).

## 10. Problems found and plan for Milestone 2

Problems:

1. Seasonal columns are highly correlated (month vs week number), which makes
   the linear coefficients unstable.
2. ADR is right-skewed: the linear model under-predicts the expensive bookings
   and the error grows with the price.
3. `ArrivalDateYear` is not in the feature set, so the model cannot learn that
   prices rose from 2015 to 2017. To be discussed with the preprocessing owner
   (we did not change the shared feature set).
4. `TotalOfSpecialRequests` may be filled in after the booking is confirmed.
   This is a borderline case for the prediction point and should be checked in
   the final leakage audit.

Plan:

- Add the other regression models from the spec: **Decision Tree, Random
  Forest, XGBoost / gradient boosting, KNN, SVR (RBF), MLP**, all with the same
  CV protocol, so the comparison is fair.
- **Tune** every model with `RandomizedSearchCV` / `GridSearchCV` on the train
  split (CV scoring: negative RMSE or MAE), document the search spaces, and
  report baseline vs tuned in one table.
- Try a `log1p(ADR)` target (`TransformedTargetRegressor`) and a regularized
  linear model (Ridge) to handle the correlated seasonal columns.
- Run **PCA** with and without it on at least two regression models.
- Evaluate on the **test split only once**, for the final selected models.

## 11. Files

| File | What it is |
|---|---|
| `src/regression/linear_baseline.py` | all regression baseline code |
| `main.py` (`regress` command) | runs it from the command line |
| `tests/test_regression.py` | checks the feature set has no outcome columns, the metrics, and that the pipeline works (including unseen categories) |
| `outputs/regression/tables/baseline_metrics.csv` | CV mean/std and train metrics for both models |
| `outputs/regression/tables/cv_folds.csv` | scores of every fold |
| `outputs/regression/tables/coefficients.csv` | Linear Regression coefficients |
| `outputs/regression/figures/pred_vs_actual.png` | predicted vs actual ADR |
| `outputs/regression/figures/residuals.png` | residual histogram and residuals vs prediction |
| `outputs/regression/figures/coefficients.png` | 15 largest coefficients |
| `artifacts/linear_regression_baseline.pkl` | saved pipeline (not in git, made by the run command) |
