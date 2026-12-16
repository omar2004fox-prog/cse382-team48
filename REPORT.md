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

`outputs/classification/comparison.csv`. 3-fold grouped CV on 39,827 training rows (cancel rate
0.3137). Accuracy, precision, recall and F1 in this table use threshold 0.5. **ADR is not an
input** (`selected_model.json`, list "features"; test `test_classifier_does_not_use_adr`).

| Model | Config | PR-AUC | ROC-AUC | Accuracy | Precision | Recall | F1 | Fit s / fold |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Prior predictor | reference | 0.3137 | 0.5000 | 0.6863 | 0.0000 | 0.0000 | 0.0000 | 0.16 |
| Logistic Regression | baseline | 0.5729 ± 0.0006 | 0.7365 | 0.7218 | 0.6457 | 0.2505 | 0.3609 | 0.31 |
| Logistic Regression | tuned | 0.5776 ± 0.0010 | 0.7394 | 0.6552 | 0.4691 | 0.7543 | 0.5785 | 0.44 |
| Random Forest | baseline | 0.5864 ± 0.0015 | 0.7449 | 0.7226 | 0.5761 | 0.4373 | 0.4972 | 0.40 |
| Random Forest | tuned | 0.6281 ± 0.0041 | 0.7737 | 0.7372 | 0.6774 | 0.3095 | 0.4248 | 0.56 |
| XGBoost | baseline | 0.6235 ± 0.0049 | 0.7700 | 0.7344 | 0.6243 | 0.3843 | 0.4757 | 0.26 |
| **XGBoost** | **tuned** | **0.6289 ± 0.0027** | 0.7742 | 0.7370 | 0.6446 | 0.3599 | 0.4619 | 0.49 |

Interpretation:
- Every model beats the prior predictor (PR-AUC 0.57-0.63 against 0.31). The tree ensembles rank
  cancellations better than logistic regression (ROC-AUC about 0.77 against 0.74).
- Tuned XGBoost (0.6289) and tuned Random Forest (0.6281) are practically tied: the difference is
  smaller than one fold's standard deviation. The rule (highest mean CV PR-AUC) picks XGBoost.
- Tuned Logistic Regression chose `class_weight=balanced`, which moves its predictions toward
  "canceled": recall rises from 0.2505 to 0.7543, accuracy falls. PR-AUC and ROC-AUC do not depend
  on a threshold, which is why they are used to choose the model.
- At the time of booking the task is hard: the columns that would make it easy (special requests,
  status, assigned room) are only known later (Section 11).

**Decision threshold** (`outputs/classification/threshold_search.csv`, `threshold_search.png`,
`oof_confusion_matrices.csv`, `oof_roc_pr.png`). `cross_val_predict` gives every training row a
probability from a model that did not see that row (out-of-fold). Thresholds 0.10 to 0.90 in steps
of 0.01 were tried; the best F1 for the canceled class is at **0.30** (F1 0.6049, precision 0.4962,
recall 0.7747), against F1 0.4619 (precision 0.6446, recall 0.3599) at 0.5. The value is written
to `config.yaml` (`threshold: 0.3`) and used and shown by the CLI and the app. The test set was
not used. Out-of-fold confusion matrices [TN, FP, FN, TP]: threshold 0.5 → 24,856 / 2,479 / 7,996 /
4,496; threshold 0.30 → 17,508 / 9,827 / 2,814 / 9,678. F1 weighs a missed cancellation and a false
alarm equally; with real costs a different threshold could be better.

## 8. PCA and LDA

TODO

## 9. Task C: Clustering

TODO

## 10. Final model selection, test-set evaluation and time-based check

TODO

### 10.1 Time-based check (inside the training data)

TODO

## 11. Leakage audit

### 11.1 Rule

A column is an input only if its value is **known and fixed at the time of booking**. Everything
learned from data (median, scaling, one-hot categories, PCA, LDA, model parameters, threshold) is
learned **only from training rows**, and inside CV only from the training folds.

### 11.2 Column-by-column decisions

| Column | Reg. | Clf. | Clust. | Reason |
|---|:-:|:-:|:-:|---|
| `ReservationStatus` | ✗ | ✗ | ✗ | **Direct target leakage:** Canceled / No-Show always means IsCanceled = 1 (`leakage_reservation_status.csv`) |
| `ReservationStatusDate` | ✗ | ✗ | ✗ | the date of the final status: for a cancellation it is the cancellation date, otherwise the check-out date. It is set after the outcome |
| `AssignedRoomType` | ✗ | ✗ | ✗ | set at **check-in**; a canceled booking is never assigned a room |
| `BookingChanges` | ✗ | ✗ | ✗ | counter that grows until check-in or cancellation; an early cancellation has less time to collect changes |
| `RequiredCarParkingSpaces` | ✗ | ✗ | ✗ | mostly recorded on arrival; canceled bookings almost never have one |
| `TotalOfSpecialRequests` | ✗ | ✗ | ✗ | requests can be added **after** booking, and guests who will cancel have less time to add them, so the count indirectly says "this guest will arrive" |
| `Country` | ✗ | ✗ | ✗ | often captured or corrected at check-in (document check) |
| `ArrivalDateYear` | ✗ | ✗ | ✗ | not leakage, but a calendar year cannot generalise to future years |
| `Company` (ID) | only `HasCompany` | only `HasCompany` | ✗ | 207 sparse codes; whether there is a company is known at booking |
| `Agent` (ID) | ✓ | ✓ | ✗ | known at booking; rare agents grouped; meaningless as a distance |
| `DepositType` | ✓ | ✓ | ✗ | agreed at booking. "Non Refund" is canceled with rate 0.9981 (`cancel_rate_by_category.csv`), a quirk of this dataset (group blocks), not leakage |
| `ADR` | **target** | ✗ | ✓ | the classifier does not use it: in the app only a *predicted* ADR would be available, so training and prediction would differ. In clustering it is the agreed price level |
| `IsCanceled` | ✗ | **target** | ✗ | never an input elsewhere; **not used anywhere in clustering** |
| `DaysInWaitingList` | ✓ | ✓ | ✗ | known when the booking is confirmed |
| LeadTime, arrival month / week / day, nights, guests, Meal, MarketSegment, DistributionChannel, ReservedRoomType, CustomerType, IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled | ✓ | ✓ | partly | part of the booking request or of the customer's history *before* this booking |

### 11.3 Indirect leakage risks and how they are handled

| Risk | Task | Handling |
|---|---|---|
| Copies of the same booking in train and test | all | exact duplicates and input+target duplicates removed; grouped split and grouped CV; 0 groups on both sides (`row_counts.csv`) |
| Preprocessing fitted on all data | all | imputer, scaler, encoder, PCA and LDA are pipeline steps; refit in every CV fold; final fit on train only |
| Choosing anything with the test set | supervised | models, settings and threshold are chosen in steps 3-4 from training data; step 8 only measures and refuses a second run |
| Threshold chosen on the same rows it is scored on | classification | out-of-fold probabilities (`cross_val_predict`), so each row is scored by a model that did not see it |
| Supervised projection (LDA) leaking labels | classification | LDA is inside the pipeline, fitted on the training folds only |
| Cleaning rules that use statistics | all | every row filter is row-level (duplicates, zero guests, ADR range, nights) |
| Outcome-dependent clusters | clustering | no outcome or post-booking columns; k chosen by silhouette / Davies-Bouldin; profiles do not show cancellation |
| Target used as a feature | regression | ADR is never an input of the ADR model; the ADR row filter only removes invalid prices and is applied to train and test alike |
| Different inputs in training and in the app | classification | the classifier does not use ADR, so the app gives it exactly the training columns |

### 11.4 Separation of the stages

`step1` (cleaning, groups, split; the test set is put aside) → `step2` (EDA, describes only) →
`step3`/`step4` (pipelines `prep → model`, grouped CV and grid search on train, selection and
threshold from CV, models saved) → `step5`/`step6` (clustering, PCA/LDA on train) → `step7`
(time check on train) → `step8` (one test evaluation). The CLI and the app only load the saved
pipelines.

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
