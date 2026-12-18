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

| Task | Target | Prediction point | Use |
|---|---|---|---|
| A. Regression | `ADR` (EUR per night) | time of booking | price a new booking from its known details |
| B. Classification | `IsCanceled` | time of booking | flag bookings that are likely to be canceled |
| C. Clustering | none | time of booking | describe booking segments without any outcome |

A column may be an input **only if its value is known and fixed when the booking is made**.
Section 11 applies this rule to every column.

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

`python step1_prepare_data.py`, functions `clean_data`, `make_group_ids` (`helpers.py`) and
`grouped_split` (step 1). Row counts: `outputs/data/row_counts.csv`.

| Step | Rows | Cancel rate |
|---|---:|---:|
| raw H2.csv | 79,330 | |
| after removing exact duplicate rows | 53,428 | |
| after removing bookings with zero guests | 53,274 | |
| after removing rows with the same inputs and targets | 49,734 | 0.3136 |
| train | 39,827 | 0.3137 |
| test | 9,907 | 0.3135 |
| train rows used for ADR | 39,113 | |
| test rows used for ADR | 9,710 | |
| groups found in both train and test | **0** | |

1. **Exact duplicates** are removed: H2 has no booking ID, and a copy in train and test would let
   the model "remember" test answers.
2. **Zero-guest bookings** are removed: they are not real bookings.
3. **Rows that repeat the model inputs and both targets** are removed. Many rows differ only in
   columns the models never see (for example ReservationStatusDate or Country); for the model
   they are exact copies.
4. **Groups.** Rows that still share all model inputs (with a different target) get the same group
   number. The 80/20 split (`GroupShuffleSplit`, random_state 42) keeps every group on one side,
   and so do the cross-validation folds (`GroupKFold`). Result: 0 groups on both sides.
5. **ADR rows.** The regression uses only rows with 0 < ADR ≤ 1,000 and at least one night
   (`regression_rows`): free rooms and the 5,400 typo are not prices. This row filter is applied
   to train (step 3) and test (step 8) in the same way.

One split serves all tasks. This is possible because the classifier and the regressor use exactly
the same inputs (the classifier does not use ADR, Section 7).

**Limitation:** without a booking ID, some removed rows may be real, separate bookings with
identical details. All rates describe the de-duplicated data (cancel rate 0.3136).

## 4. Features and preprocessing

### 4.1 Inputs (`helpers.py`: `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`)

| Task | Numeric | Text (categorical) | Columns after preprocessing |
|---|---|---|---:|
| Regression and classification (the same inputs) | LeadTime, ArrivalDateWeekNumber, ArrivalDateDayOfMonth, StaysInWeekendNights, StaysInWeekNights, Adults, Children, Babies, IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled, DaysInWaitingList, TotalNights, TotalGuests, HasAgent, HasCompany, IsFamily, IsWeekendOnly (18) | ArrivalDateMonth, Meal, MarketSegment, DistributionChannel, ReservedRoomType, DepositType, Agent, CustomerType (8) | 67 (`outputs/pca_lda/chosen_k.json`) |
| Clustering | LeadTime, TotalNights, TotalGuests, ADR, PreviousCancellations (log1p), IsRepeatedGuest (0/1) | MarketSegment, CustomerType, Meal | |

**Engineered features** (`add_features`, row by row, known at booking): TotalNights, TotalGuests,
HasAgent, HasCompany, IsFamily (children or babies), IsWeekendOnly. They use only values from the
same row, so the same code computes them for a new booking in the CLI and the app.

### 4.2 Preprocessing (`build_preprocessor`, always inside the model pipeline)

- **Numbers:** missing → median of the training rows (only Children has 4 missing values), then
  `StandardScaler` (needed by linear and logistic regression and by PCA).
- **Text:** missing → "None" (for Agent this means "no agent"), then `OneHotEncoder` with
  `min_frequency=0.01` and `handle_unknown="infrequent_if_exist"`: values in under 1% of training
  rows share one "infrequent" column, and a value never seen in training also goes there.
- **Clustering** (`build_cluster_preprocessor`): count columns → median → log1p → scale, so long
  tails do not dominate the distances; IsRepeatedGuest stays 0/1; text columns as above.
- Every model is `Pipeline([("prep", ...), ("model", ...)])` (PCA/LDA go in between). The
  preprocessing is therefore **refit on the training part of every CV fold** and saved together
  with the model.

## 5. Experimental protocol and hyperparameter tuning

| Item | Setting (`config.yaml`, step scripts) |
|---|---|
| Seed | random_state 42 for the split, samples and every model |
| Validation | 3-fold grouped CV (`GroupKFold`) on the training rows only; the same folds for every model, baseline and tuned |
| Search | `GridSearchCV`, small grids (8 combinations; 5 for Ridge) |
| Selection metric | regression: RMSE; classification: PR-AUC (average precision), because only about 31% of bookings are canceled |
| Also recorded | MAE, MSE, R² / accuracy, precision, recall, F1, ROC-AUC; fit time per fold; total search time |
| Test set | not read by steps 2-7; scored once in step 8 |

**Search spaces** (functions `tuning_grids` in step 3 and step 4; every candidate is saved in
`outputs/<task>/tuning_<model>.csv`):

| Model | Grid |
|---|---|
| Regression: Linear → Ridge | alpha ∈ {0.01, 0.1, 1, 10, 100} (Linear Regression has no hyperparameters, so Ridge is its tuned version) |
| Regression: Random Forest (200 trees) | max_depth ∈ {20, None} × min_samples_leaf ∈ {2, 5} × max_features ∈ {0.3, 0.5} |
| Regression: XGBoost | n_estimators ∈ {300, 600} × learning_rate ∈ {0.05, 0.1} × max_depth ∈ {6, 8} |
| Classification: Logistic Regression | C ∈ {0.01, 0.1, 1, 10} × class_weight ∈ {None, balanced} |
| Classification: Random Forest (200 trees) | max_depth ∈ {10, 20} × min_samples_leaf ∈ {2, 5} × class_weight ∈ {None, balanced} |
| Classification: XGBoost (300 trees) | learning_rate ∈ {0.05, 0.1} × max_depth ∈ {6, 8} × scale_pos_weight ∈ {1, 2} |
| Clustering | k = 2…10; GMM covariance ∈ {full, diag}; Agglomerative linkage ∈ {ward, average, complete} |

**Best configurations** (`best_params` and `search_seconds` columns of the two `comparison.csv` files):

| Model | Best parameters | Search time |
|---|---|---:|
| Reg. Ridge | alpha = 0.01 | 3.2 s |
| Reg. Random Forest | max_depth None, max_features 0.5, min_samples_leaf 2 | 18.2 s |
| Reg. XGBoost | learning_rate 0.1, max_depth 8, n_estimators 600 | 17.7 s |
| Clf. Logistic Regression | C = 10, class_weight balanced | 9.6 s |
| Clf. Random Forest | class_weight None, max_depth 20, min_samples_leaf 2 | 18.8 s |
| Clf. XGBoost | learning_rate 0.05, max_depth 8, scale_pos_weight 1 | 13.5 s |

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

`outputs/pca_lda/` (`chosen_k.json`, `explained_variance_*.csv/png`, `comparison.csv`). PCA and LDA
are pipeline steps after the preprocessing, so they are fitted on the training folds only. The
models use default settings (so the "original" rows equal the baselines in Sections 6 and 7).

### 8.1 Explained variance and the number of components

| | Regression rows | Classification rows |
|---|---:|---:|
| Columns entering PCA | 67 | 67 |
| PC1 / PC2 variance | 0.1634 / 0.1102 | 0.1663 / 0.1104 |
| First 10 components (cumulative) | 0.7411 | 0.7413 |
| **k kept (smallest k with ≥ 95%)** | **24** (0.9515) | **24** (0.9505) |

Rule: keep the smallest number of components that explains at least 95% of the variance
(`explained_variance_regression.png`, `explained_variance_classification.png`).

### 8.2 With and without PCA, and LDA (`comparison.csv`)

| Task | Model | Features | Main CV score | Other | Fit s / fold |
|---|---|---|---:|---|---:|
| Regression | Linear Regression | original | RMSE **22.04** | R² 0.696 | 0.19 |
| Regression | Linear Regression | PCA (24) | RMSE 29.57 | R² 0.4529 | 0.17 |
| Regression | XGBoost | original | RMSE **17.35** | R² 0.8116 | 0.24 |
| Regression | XGBoost | PCA (24) | RMSE 22.15 | R² 0.6932 | 0.28 |
| Classification | Logistic Regression | original | PR-AUC **0.5729** | ROC-AUC 0.7365 | 0.30 |
| Classification | Logistic Regression | PCA (24) | PR-AUC 0.5280 | ROC-AUC 0.7151 | 0.18 |
| Classification | Logistic Regression | LDA (1) | PR-AUC 0.5665 | ROC-AUC 0.7295 | 0.26 |
| Classification | XGBoost | original | PR-AUC **0.6235** | ROC-AUC 0.7700 | 0.25 |
| Classification | XGBoost | PCA (24) | PR-AUC 0.5826 | ROC-AUC 0.7407 | 0.28 |
| Classification | XGBoost | LDA (1) | PR-AUC 0.5566 | ROC-AUC 0.7231 | 0.30 |

Interpretation:
- **PCA lowers every score.** PCA keeps the directions with the most *variance*, not the directions
  that predict ADR or cancellation. After scaling, each numeric column has variance 1 while a one-hot
  column has at most 0.25, so the kept components mostly describe the numeric columns; rare but
  useful categories (for example DepositType "Non Refund" or single agents) fall into the dropped 5%.
  For XGBoost, PCA also mixes the columns, so a tree can no longer split on one meaningful column.
- **LDA** keeps the single direction that best separates the two classes (it uses the labels, but
  only on the training folds). For the linear Logistic Regression this loses little (0.5729 → 0.5665);
  for XGBoost it removes the non-linear structure the trees use (0.6235 → 0.5566).
- **Decision:** the deployed models use the original features. The fitted PCA and LDA pipelines are
  saved anyway (`models/logistic_pca.joblib`, `models/logistic_lda.joblib`).

## 9. Task C: Clustering


`outputs/clustering/` (`search.csv`, `comparison.csv`, `floor_check.csv`, `k2_vs_k3.csv`,
`*_profiles.csv`; figures `*_search.png`, `*_pca2d.png`, `agglomerative_dendrogram.png`).

**Variables and why.** LeadTime (how far ahead people plan), TotalNights and TotalGuests (shape of
the trip), ADR (price level agreed at booking), IsRepeatedGuest and PreviousCancellations (history
before this booking), MarketSegment, CustomerType and Meal (how and what was sold). Not used: any
outcome or post-booking column (Section 11), Agent and Company codes (a distance between two ID
codes means nothing), Country, and arrival dates (they describe the calendar, not the customer).
**IsCanceled and ReservationStatus are not used to build, choose or describe the clusters.**

**Data.** Training rows only, identical rows on these columns kept once: 36,517 rows. K-Means and
GMM use all 36,517 rows. Agglomerative uses a random sample of 5,000 rows (random_state 42) because
it needs memory for every pair of rows; the dendrogram uses the same sample. The silhouette on the
full data is computed on a 10,000-row sample.

**Rule for k** (no labels): try k = 2…10 (and covariance type / linkage); take the highest
silhouette among settings whose **smallest cluster holds at least 2%** of the rows; a tie goes to the
lower Davies-Bouldin. Without the floor, average and complete linkage would "win" with a silhouette
of 0.79 by cutting off a tiny group (smallest cluster 0.0014, `search.csv`).

| Algorithm | Config | k | Silhouette ↑ | Davies-Bouldin ↓ | Smallest cluster | Rows |
|---|---|---:|---:|---:|---:|---:|
| K-Means | baseline (defaults, k = 8) | 8 | 0.1968 | 1.3909 | 0.0138 | 36,517 |
| K-Means | **optimized** (k = 2) | 2 | **0.2674** | 1.8943 | 0.2988 | 36,517 |
| GMM | baseline (8 components, full)¹ | 8 | 0.0959 | 2.7306 | 0.0102 | 36,517 |
| GMM | **optimized** (full, k = 2) | 2 | **0.4430** | 2.0744 | 0.0768 | 36,517 |
| Agglomerative | baseline (defaults: ward, k = 2) | 2 | 0.6135 | 1.3840 | 0.0306 | 5,000 |
| Agglomerative | **optimized** (ward, k = 2) | 2 | 0.6135 | 1.3840 | 0.0306 | 5,000 |

¹ scikit-learn's default GMM has 1 component, which is not a clustering, so the baseline uses 8
components like K-Means. The optimized Agglomerative model is the same as its default: the search
confirmed the default, it did not improve it. GMM BIC is in `search.csv` but keeps falling as k
grows (for full covariance from -3,202,389.1 at k = 2 to -5,227,874.3 at k = 10), so it is not used
to choose k.

**Choice of k.** For k ≥ 3 the silhouette stays low (`search.csv`): K-Means 0.1704-0.2583,
GMM 0.0781-0.3107, Ward 0.1613-0.2358. The data form overlapping groups rather than sharp clusters.

**Sensitivity to the size floor** (`floor_check.csv`):

| Algorithm | Floor 1% | Floor 2% (used) | Floor 5% |
|---|---|---|---|
| K-Means | k = 2 | k = 2 | k = 2 |
| GMM | k = 2 (full) | k = 2 (full) | k = 2 (full) |
| Agglomerative | k = 2 (ward) | k = 2 (ward) | no setting passes |

The chosen k does not depend on the exact floor.

**k = 2 versus k = 3** (`k2_vs_k3.csv`, best allowed setting at each k):

| Algorithm | k = 2: silhouette / DB / smallest | k = 3: silhouette / DB / smallest |
|---|---|---|
| K-Means | 0.2674 / 1.8943 / 0.2988 | 0.2583 / 1.4941 / 0.0229 |
| GMM | 0.4430 / 2.0744 / 0.0768 (full) | 0.3107 / 2.1873 / 0.0200 (diag) |
| Agglomerative | 0.6135 / 1.3840 / 0.0306 (ward) | 0.2249 / 1.8339 / 0.0306 (ward) |

For GMM and Ward, k = 2 is better on both measures. For K-Means the two measures disagree:
silhouette prefers k = 2, Davies-Bouldin prefers k = 3. We keep k = 2 because the rule (silhouette
first) was fixed before the search; k = 3 is a reasonable alternative that adds a small group.

**Interpretation** (cluster means of the original values, `*_profiles.csv`):

| Algorithm | Cluster | Share | Profile | Name |
|---|---|---:|---|---|
| K-Means | 0 | 0.701 | lead time 102.25 days, 3.82 nights, 2.27 guests, ADR 119.64 | Planned leisure stays |
| K-Means | 1 | 0.299 | lead time 23.87 days, 1.94 nights, 1.58 guests, ADR 100.42 | Short-notice short trips |
| GMM | 0 | 0.923 | new guests, mostly Online TA, ADR 117.12 | Mainstream new guests |
| GMM | 1 | 0.077 | IsRepeatedGuest 0.33, 0.49 previous cancellations, mostly Corporate, ADR 75.22 | Returning / corporate guests |
| Ward | 0 | 0.969 | ADR 117.14, almost no history | Mainstream |
| Ward | 1 | 0.031 | ADR 48.32, 0.92 previous cancellations, IsRepeatedGuest 0.35, mostly Corporate | Low-rate guests with history |

K-Means gives the most useful business split: planning horizon, stay length and party size move
together. GMM and Ward instead isolate a small group of returning guests with a booking history.
The optimized K-Means pipeline is saved as `models/cluster_kmeans.joblib`.



## 10. Final model selection, test-set evaluation and time-based check

**Rule, fixed before testing:** regression, the configuration with the lowest mean CV RMSE;
classification, the highest mean CV PR-AUC. Baseline and tuned versions of all three models compete.
The choice and the threshold are made in steps 3-4 from training data only
(`outputs/regression/selected_model.json`, `outputs/classification/selected_model.json`).

| Task | Deployed model | CV score (train) |
|---|---|---|
| Regression | **XGBoost (tuned)** | RMSE 16.409 (MAE 10.1297, R² 0.8315) |
| Classification | **XGBoost (tuned)**, threshold 0.3 | PR-AUC 0.6289 (ROC-AUC 0.7742) |

**Test set, scored once** (`python step8_final_test.py`; `outputs/final/test_regression.csv`,
`test_classification.csv`; figures `test_predicted_vs_actual.png`, `test_confusion_matrix.png`):

| Regression | Test rows | MAE | RMSE | MSE | R² | CV RMSE |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost (tuned) | 9,710 | 9.8612 | **16.5386** | 273.5238 | 0.8259 | 16.409 |

| Classification | Threshold | PR-AUC | ROC-AUC | Accuracy | Precision | Recall | F1 | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| XGBoost (tuned), deployed | 0.3 | 0.6433 | 0.7816 | 0.6850 | 0.4985 | **0.7824** | **0.6089** | 4,356 / 2,445 / 676 / 2,430 |
| XGBoost (tuned), for comparison | 0.5 | 0.6433 | 0.7816 | 0.7448 | 0.6698 | 0.3670 | 0.4742 | 6,239 / 562 / 1,966 / 1,140 |

- The test scores are close to the CV estimates (RMSE 16.5386 test against 16.409 CV; PR-AUC 0.6433
  test against 0.6289 CV; F1 at 0.3: 0.6089 test against 0.6049 out-of-fold). There is no sign that
  the choices were overfitted to the CV folds.
- At threshold 0.3 the model finds 0.7824 of the cancellations, with precision 0.4985. At 0.5 it
  would find only 0.3670 of them.

### 10.1 Time-based check (inside the training data)

`python step7_time_check.py` → `outputs/time_check/time_check.csv`. The training rows were sorted by
booking date (arrival date minus lead time). The chosen models (same settings) were fitted on the
earliest 80% and scored on the latest 20%. All rows of a duplicate group stay on the same side.

| Task | Fit rows (booking dates) | Validation rows (booking dates) | Time-based score | CV score |
|---|---|---|---|---|
| Regression | 31,224 (2014-10-17 to 2017-08-08) | 7,889 (2017-02-03 to 2017-08-30) | RMSE 29.6046, MAE 21.8486, R² 0.5792 | RMSE 16.409, MAE 10.1297, R² 0.8315 |
| Classification | 31,820 (2014-10-17 to 2017-08-08) | 8,007 (2017-02-03 to 2017-08-30) | PR-AUC 0.4789, ROC-AUC 0.7099, F1 0.5566 at 0.3 | PR-AUC 0.6289, ROC-AUC 0.7742, out-of-fold F1 0.6049 |

3 fit rows (per task) have a booking date inside the validation period: an identical row of their
group was booked earlier, so the whole group sits on the early side.

The random grouped CV is **optimistic for future bookings**, for both tasks. Prices rise from year
to year and the models have no year input, so they cannot follow the rise; cancellation behaviour
also changes over time. Read the main results as estimates for bookings from the same period.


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

**Saved artifacts** (`models/`, made by the steps, not in the ZIP): `regression_model.joblib`
(XGBoost pipeline), `classification_model.joblib` (XGBoost pipeline), `allowed_values.json` (values
seen in training), `cluster_kmeans.joblib`, `logistic_pca.joblib`, `logistic_lda.joblib`. Each
model file is a full `Pipeline`: raw booking columns in, prediction out. Step 3 and step 4 create the
two models from training data, so the CLI and the app work before step 8.

**CLI** (`predict.py`): reads `examples/booking_example.json` (or `--input`), accepts changes with
`--set Column=Value`, validates, then prints the ADR, the cancellation probability, the decision with
the threshold, and the time per prediction in ms. If a model file is missing it prints
"Model not found. Run step3_regression.py and step4_classification.py first."

**Command runner** (`main.py`): one entry point that runs a step by name, without changing any
step file. A dictionary maps each command to its script (`prepare` → step 1, `analyze`, `regression`,
`classification`, `cluster`, `pca-lda`, `time-check`, `evaluate` → step 8, `all` → `run_all.py`,
`predict` → `predict.py` with the same options, `app` → `streamlit run app.py`). The script runs with
`subprocess.run` and the same Python (`sys.executable`), and its exit code is passed on, so
`python main.py predict --set Meal=XYZ` exits with code 1 like `predict.py`. No command or an unknown
command prints the list and exits with code 1.

**Input validation** (`validate_input(row)` in `predict.py`, used by the CLI and the app):
- Fixed columns (ArrivalDateMonth, Meal, MarketSegment, DistributionChannel, ReservedRoomType,
  DepositType, CustomerType): a value not seen in training is an **error** listing the allowed
  values, e.g. "Meal 'XYZ' is not allowed. Allowed values: BB, FB, HB, SC."
- Open columns (Agent, Company): an unseen value is only a **warning**; the encoder treats it as rare.
- Impossible numbers are errors: missing required values, text instead of numbers, decimals,
  negative values, week outside 1-53, day outside 1-31, Adults = 0 with no children, 0 nights.
- Missing Children is a warning (the pipeline fills it with the training median).
- The CLI exits with code 1 on any error; the app shows the errors and no prediction.

**Streamlit app** (`streamlit run app.py`):

| Brief §13 requirement | Where |
|---|---|
| View dataset information and analysis results | page "Data and EDA" |
| Train models or load trained artifacts | the app loads the saved artifacts; training is done by the step scripts |
| View model comparison | pages "Regression (ADR) results" and "Classification (IsCanceled) results" |
| Run or inspect tuning results | same pages: best parameters and every grid candidate (`tuning_*.csv`) |
| ADR and IsCanceled prediction | page "Predict" (live) |
| Run or view clustering | page "Clustering" |
| Selected model and its evaluation | "Predict" page (models in use and rule) and page "Final test and time check" |

**Real-time prediction.** The Predict page has no form and no button: every change of an input
reruns the script and both predictions update at once. The models are loaded **once** with
`st.cache_resource` and never retrained. The page shows the ADR, the cancellation probability, the
decision and threshold, the prediction time of each model in ms and the one-time load time. The app
never writes files (checked with Streamlit `AppTest`, see `REQUIREMENTS_CHECKLIST.md`).

## 13. Changes in this version

| Change | Why |
|---|---|
| Code rebuilt as eight step scripts + `helpers.py`, no classes | easier to read, run and explain |
| One grouped train/test split for all tasks | possible because both supervised models use the same inputs |
| Classifier without ADR from the start | training and prediction use the same columns |
| `GroupKFold` for both tasks | simpler than a stratified grouped split; folds are identical in every step |
| `GridSearchCV` with small grids instead of `RandomizedSearchCV` | a fixed grid is easier to explain and reproduce; every step runs in about a minute |
| Threshold chosen in step 4 and written to `config.yaml` | used by the CLI and the app; the test set is not involved |
| Clustering floor check (1%, 2%, 5%) and k = 2 vs k = 3 table built in | show that the choice of k is stable |
| Time-based check as a regular step | shows how the models would do on later bookings |
| The special-request ablation of the earlier version was not rebuilt | the column stays excluded for the reason in Section 11.2 |

All decisions are listed with their reasons in `DECISIONS.md`.

## 14. Reproducibility

From the `new_version` folder:

```
python -m venv .venv
.venv\Scripts\activate                 (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt        (pinned versions; Python 3.13)
python run_all.py                      (steps 1-8; H2.csv is downloaded if missing)
python -m pytest tests -q
python predict.py
streamlit run app.py
```

The same steps can be run by name with `main.py`, for example `python main.py all`,
`python main.py predict` and `python main.py app` (README, "Run one step by name").

Every random step uses random_state 42, the CV folds are fixed (`GroupKFold`), and all settings
are in `config.yaml`. Rounded results are identical between runs; the only exception seen is
that Random Forest, which uses all CPU cores, can change a threshold-based score in the 4th
decimal (`DECISIONS.md`, D39). A fresh copy without data outputs or models was rebuilt by following the
README (`REQUIREMENTS_CHECKLIST.md`, audit).

## 15. Team contributions

TODO: to be completed by the team (one row per member: name, student ID, GitHub account, role,
parts owned, main files and commits).

| Member | GitHub | Role | Contribution (files / commits) |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

## 16. Limitations

1. **No booking ID.** Removing duplicates may also remove real, identical bookings. All rates and
   probabilities describe the de-duplicated data (cancel rate 0.3136, against 0.4173 in the raw file).
2. **Timing of some columns is uncertain.** The source paper does not say when every field is
   recorded. Special requests, Country and parking were excluded on the safe side. ADR is used for
   clustering; its stored value may include later price changes.
3. **One random split, not a time split.** The time-based check (Section 10.1) shows that scores on
   later bookings are lower (ADR RMSE 29.6046 against 16.409 in CV).
4. **Threshold.** 0.3 maximises out-of-fold F1; real costs of an empty room versus an overbooking
   are not in the data.
5. **Small search.** 8 combinations per model and 3 folds; better settings may exist.
6. **Weak cluster structure.** K-Means silhouette 0.2674: the segments are useful descriptions,
   not sharp natural groups. Agglomerative results come from a 5,000-row sample.
7. **DepositType "Non Refund"** (cancel rate 0.9981) is a legal booking-time input but a quirk of
   the dataset; the classifier relies on it.
