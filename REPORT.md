# CSE382 Final Report: City Hotel (H2) Booking Demand
### Regression (ADR) · Classification (IsCanceled) · Clustering · PCA/LDA · End-to-end application

**Team:** TODO (names, student IDs, GitHub accounts; see Section 15)
**Repository:** https://github.com/omar2004fox-prog/cse382-team49 · **Submitted commit SHA:** TODO
**Dataset:** Hotel Booking Demand, City Hotel `H2.csv` (António, Almeida & Nunes, *Data in Brief* 22, 2019).

> **Note on this version.** The code was rebuilt in a simpler form (folder `new_version/`: eight
> step scripts, a helper file, a CLI and a Streamlit app, no classes). Every result in this report
> comes from a fresh run of `python run_all.py` in `new_version/`, with seed 42. Each table names
> the output file its numbers come from. Numbers from the earlier version of the code are not used.

---

## Contents
1. Problem and prediction point
2. Data understanding
3. Cleaning, de-duplication and the grouped split
4. Features and preprocessing
5. Experimental protocol and hyperparameter tuning
6. Task A: Regression (ADR)
7. Task B: Classification (IsCanceled) and the decision threshold
8. PCA and LDA
9. Task C: Clustering
10. Final model selection, test-set evaluation and time-based check
11. Leakage audit
12. Application (CLI and Streamlit) and saved pipelines
13. Changes in this version
14. Reproducibility
15. Team contributions
16. Limitations

---

## 1. Problem and prediction point

TODO

## 2. Data understanding

`python step2_eda.py` → `outputs/eda/` (6 tables, 8 figures); file check by step 1.

- **File check** (`outputs/data/data_check.csv`): 79,330 rows (expected 79,330), 31 columns
  (expected 31), arrival years 2015 to 2017. All checks passed. The source column names are kept
  unchanged, so no renaming map is needed.
- **Missing values** (`column_overview.csv`): Company 75,641 (95.35%), Agent 8,131 (10.25%),
  Country 24 (0.03%), Children 4 (0.01%). For Agent and Company, missing means "no agent / no company".
- **Duplicates** (`unusual_values.csv`): 25,902 exact duplicate rows (share 0.3265). Their
  cancellation rate is 0.6584, against 0.4173 for all rows, so keeping them would distort both
  the evaluation and the class balance.
- **Unusual values** (`unusual_values.csv`): 1,208 rows with ADR = 0, 1 row with ADR above 1,000
  (the highest ADR is 5,400, a typing error), 167 bookings with zero guests, 331 with zero nights.
- **Skew and outliers** (`numeric_summary.csv`, `numeric_histograms.png`, `numeric_boxplots.png`,
  `skewed_raw_vs_log.png`): LeadTime skew 1.39 (mean 109.7, median 74), PreviousCancellations
  16.585, DaysInWaitingList 10.305, Babies 44.775, ADR 23.162 (because of the 5,400 typo). This is
  why clustering applies log1p to the count columns.
- **Cardinality** (`column_overview.csv`): Agent 223 codes, Company 207, Country 166,
  ReservationStatusDate 864 dates. Rare codes are grouped by the encoder (Section 4).
- **Signals** (`cancel_rate_by_category.csv`, `cancel_rate_by_category.png`, `adr_by_month.png`):
  DepositType "Non Refund" is canceled with rate 0.9981 ("No Deposit" 0.3047); market segment
  "Groups" 0.6886, "Direct" 0.1733. ADR follows the season (figure `adr_by_month.png`).
- **Leakage evidence** (`leakage_reservation_status.csv`): ReservationStatus "Canceled" (32,186
  rows) and "No-Show" (916 rows) are always IsCanceled = 1, "Check-Out" (46,228 rows) is always 0.
  ReservationStatus is therefore the answer itself (Section 11).


## 3. Cleaning, de-duplication and the grouped split

TODO

## 4. Features and preprocessing

TODO

## 5. Experimental protocol and hyperparameter tuning

TODO

## 6. Task A: Regression (ADR)

`outputs/regression/comparison.csv`, figures `baseline_vs_tuned.png`, `predicted_vs_actual.png`.
3-fold grouped CV on 39,113 training rows (mean over folds, ± standard deviation).

| Model | Config | RMSE | MAE | MSE | R² | Fit s / fold |
|---|---|---:|---:|---:|---:|---:|
| Mean predictor | reference | 39.99 ± 0.20 | 30.97 | 1,598.9 | -0.0002 | 0.14 |
| Linear Regression | baseline | 22.04 ± 0.10 | 15.59 | 485.9 | 0.696 | 0.18 |
| Ridge | tuned | 22.04 ± 0.10 | 15.59 | 485.9 | 0.696 | 0.16 |
| Random Forest | baseline | 18.23 ± 0.14 | 11.35 | 332.4 | 0.792 | 0.78 |
| Random Forest | tuned | 17.93 ± 0.18 | 11.42 | 321.5 | 0.799 | 0.73 |
| XGBoost | baseline | 17.35 ± 0.19 | 11.40 | 301.1 | 0.812 | 0.24 |
| **XGBoost** | **tuned** | **16.41 ± 0.14** | **10.13** | **269.3** | **0.832** | 0.98 |

Interpretation:
- Both tree ensembles beat the linear model clearly (RMSE 16.41-18.23 against 22.04). ADR depends
  on combinations (season × room type × segment × party size) that a linear model cannot express.
- Tuning helps XGBoost most (RMSE 17.35 → 16.41, MAE 11.40 → 10.13), through more trees and
  deeper trees. For Random Forest the gain is small (18.23 → 17.93).
- Ridge chose the smallest alpha (0.01), so regularisation does not help: with 39,113 rows
  and 67 columns the linear model is not overfitting.
- The fold standard deviations (0.10-0.20) are much smaller than the gaps between models, so the
  ranking is reliable.

## 7. Task B: Classification (IsCanceled) and the decision threshold

TODO

## 8. PCA and LDA

TODO

## 9. Task C: Clustering

TODO

## 10. Final model selection, test-set evaluation and time-based check

TODO

### 10.1 Time-based check (inside the training data)

TODO

## 11. Leakage audit

TODO

## 12. Application and saved pipelines

TODO

## 13. Changes in this version

TODO

## 14. Reproducibility

TODO

## 15. Team contributions

TODO

## 16. Limitations

TODO
