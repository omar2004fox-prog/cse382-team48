# CSE382 - Introduction to Machine Learning
## End-to-End Machine Learning Project Report
### City Hotel Booking Demand: Regression, Classification, and Clustering

| Item | Details |
|---|---|
| **Dataset** | Hotel Booking Demand - City Hotel (`H2.csv`), 79,330 bookings, 31 source variables |
| **Prediction Point** | Time of booking (only attributes known when a reservation is created) |
| **Tasks Covered** | ADR Regression + IsCanceled Classification + Unsupervised Clustering + PCA/LDA |
| **Application** | Command-line interface (`predict.py`, `main.py`) and Streamlit web app (`app.py`) |
| **GitHub Repository** | https://github.com/omar2004fox-prog/cse382-team49 |
| **Submitted Commit SHA** | 94e5e33deffe1004473726496fa84bd7668d7150 |

---

## 1. Project Objective and Prediction Point

The goal of this project is to build a complete machine learning workflow on the **City Hotel (`H2.csv`)** dataset by Antonio, Almeida, and Nunes (2019). The system cleans raw hotel booking records, prevents data leakage through scikit-learn pipelines, compares baseline and tuned models across three tasks, evaluates dimensionality reduction (PCA and LDA), and deploys the saved pipelines in both a CLI and a Streamlit web interface.

All three tasks share one strict **prediction point: the moment a booking is made**:

| Task | Target Variable | Goal at Time of Booking |
|---|---|---|
| **Task A - Regression** | `ADR` (EUR per night) | Estimate the expected average daily room rate from booking details |
| **Task B - Classification** | `IsCanceled` (0 or 1) | Flag bookings that are likely to be canceled before arrival |
| **Task C - Clustering** | None (unsupervised) | Discover natural customer and trip segments without using outcomes |

A source column is allowed as an input feature **only if its value is already known and fixed when the reservation enters the system**. Any column recorded at check-in, check-out, or after cancellation is excluded.

---

## 2. Dataset Verification and Exploratory Data Analysis

Running `python step1_prepare_data.py` and `python step2_eda.py` verifies `H2.csv` (`outputs/data/data_check.csv`) and generates summary tables and plots (`outputs/eda/`):

- **Dataset check:** `H2.csv` only (no merge with `H1.csv`), confirmed at **79,330 rows**, **31 columns**, and arrival years **2015 to 2017**. All original column names from the dataset specification are kept unchanged.
- **Missing values (`column_overview.csv`):** `Company` is missing in 75,641 rows (95.35%), `Agent` in 8,131 rows (10.25%), `Country` in 24 rows (0.03%), and `Children` in 4 rows (0.01%). In hotel PMS records, missing `Agent` or `Company` simply means a direct booking with no agency or corporate account.
- **Duplicate records (`unusual_values.csv`):** 25,902 rows (32.65%) are exact duplicates across all 31 columns. Their cancellation rate is 65.84% compared to 41.73% overall, meaning group blocks create repeated rows that would distort evaluation and leak across splits if kept.
- **Invalid and extreme values (`unusual_values.csv`):** 1,208 rows have `ADR = 0` (complimentary rooms), 1 row has `ADR = 5,400` (a clear data-entry error; all other rows are at or below 510), 167 rows have 0 total guests, and 331 rows have 0 total nights.
- **Skewness and cardinality (`numeric_summary.csv`, `column_overview.csv`):** Count variables are strongly right-skewed (`LeadTime` skew 1.39, `DaysInWaitingList` 10.31, `PreviousCancellations` 16.59). High-cardinality ID/text columns include `Agent` (223 unique codes), `Company` (207), `Country` (166), and `ReservationStatusDate` (864).
- **Main patterns and direct leakage (`cancel_rate_by_category.csv`, `leakage_reservation_status.csv`):** Room prices follow clear monthly seasonality (`adr_by_month.png`). Bookings with `DepositType = Non Refund` cancel 99.81% of the time (vs. 30.47% for `No Deposit`), and `MarketSegment = Groups` cancels 68.86% (vs. 17.33% for `Direct`). Cross-tabulating `ReservationStatus` against `IsCanceled` shows that `"Canceled"` (32,186 rows) and `"No-Show"` (916 rows) always have `IsCanceled = 1`, while `"Check-Out"` (46,228 rows) always has `IsCanceled = 0`, confirming direct target leakage.

---

## 3. Data Cleaning and Grouped Train/Test Split

Data cleaning and splitting are implemented in `helpers.py` (`clean_data`, `make_group_ids`) and `step1_prepare_data.py` (`grouped_split`), with exact counts saved in `outputs/data/row_counts.csv`:

| Processing Stage | Remaining Rows | Cancellation Rate |
|---|---:|---:|
| Raw `H2.csv` | 79,330 | 0.4173 |
| After removing exact 31-column duplicate rows | 53,428 | - |
| After removing impossible zero-guest bookings (`Adults + Children + Babies = 0`) | 53,274 | - |
| After removing rows with identical model inputs and identical targets | 49,734 | 0.3136 |
| **Training split (80%, grouped)** | **39,827** | **0.3137** |
| **Final test split (20%, grouped)** | **9,907** | **0.3135** |
| Training rows with valid room price for ADR regression (`0 < ADR <= 1000`, `TotalNights >= 1`) | 39,113 | - |
| Test rows with valid room price for ADR regression (`0 < ADR <= 1000`, `TotalNights >= 1`) | 9,710 | - |
| **Duplicate-input groups appearing in both train and test** | **0** | - |

**Why each rule is used:**
1. **Two-stage de-duplication:** First, exact 31-column duplicates are dropped. Second, after dropping post-booking columns, rows that repeat the exact same 26 model inputs *and* both targets (`ADR` and `IsCanceled`) are dropped because they appear identical to the model.
2. **Grouped 80/20 split (`GroupShuffleSplit`, `random_state = 42`):** Some remaining rows share identical model inputs with different outcomes (for example, two rooms in one booking block where one canceled and one stayed). We assign them the same `group` ID so they are never split across train and test (**0 shared groups**). The same groups are used in 3-fold `GroupKFold` cross-validation.
3. **ADR price filter (`regression_rows`):** Complimentary stays (`ADR = 0`), zero-night entries, and the `5,400` typo are not real room prices, so they are excluded when training and testing the ADR regressor, while remaining valid reservations for cancellation classification.

---

## 4. Feature Engineering and Preprocessing Pipelines

### 4.1 Selected Features (`helpers.py`)

Both supervised models use the exact same **26 booking-time features** (expanding to **67 numerical columns** after encoding):

| Task | Numeric Features | Categorical Features |
|---|---|---|
| **Regression & Classification** (26 features -> 67 encoded columns) | `LeadTime`, `ArrivalDateWeekNumber`, `ArrivalDateDayOfMonth`, `StaysInWeekendNights`, `StaysInWeekNights`, `Adults`, `Children`, `Babies`, `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `DaysInWaitingList`, plus 6 engineered features: `TotalNights`, `TotalGuests`, `HasAgent`, `HasCompany`, `IsFamily`, `IsWeekendOnly` (18 total) | `ArrivalDateMonth`, `Meal`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `Agent`, `CustomerType` (8 total) |
| **Clustering** (9 features) | `LeadTime`, `TotalNights`, `TotalGuests`, `ADR`, `PreviousCancellations` (transformed with `log1p`), plus binary `IsRepeatedGuest` (6 total) | `MarketSegment`, `CustomerType`, `Meal` (3 total) |

**Engineered features (`add_features`):**
- `TotalNights = StaysInWeekendNights + StaysInWeekNights`
- `TotalGuests = Adults + Children + Babies` (treating missing `Children` as 0 in the sum)
- `HasAgent` and `HasCompany` (1 if an agent/company ID is present, 0 otherwise)
- `IsFamily` (1 if `Children > 0` or `Babies > 0`) and `IsWeekendOnly` (1 if weekend nights > 0 and weekday nights = 0)

Every engineered feature uses values from **that single row only**, so no dataset statistics leak across rows and the exact same function runs on a single new booking in the CLI and web app.

### 4.2 Preprocessing Inside `Pipeline` (`build_preprocessor`, `build_cluster_preprocessor`)

- **Numeric columns:** `SimpleImputer(strategy="median")` fills missing values (such as the 4 missing `Children` entries) using the training-fold median, followed by `StandardScaler()` (mean 0, unit variance) for linear models, PCA, and distance calculations.
- **Categorical columns:** `SimpleImputer(strategy="constant", fill_value="None")` marks missing IDs cleanly, followed by `OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist", sparse_output=False)`. Categories seen in less than 1% of training rows are grouped into one `"infrequent"` column (keeping the matrix at 67 columns instead of 250+), and unseen categories at prediction time map safely to that bucket.
- **Clustering columns:** Skewed count features pass through `SimpleImputer(strategy="median")` -> `FunctionTransformer(np.log1p)` -> `StandardScaler()` so extreme values do not dominate Euclidean distances; `IsRepeatedGuest` remains 0/1.
- Every supervised estimator is wrapped as `Pipeline([("prep", ...), ("model", ...)])`, ensuring preprocessing is refitted strictly inside each CV training fold and saved inside the `.joblib` model file.

---

## 5. Experimental Protocol and Hyperparameter Optimization

To keep all model comparisons fair (`config.yaml`, `step3_regression.py`, `step4_classification.py`, `step5_clustering.py`):
- **Random seed:** `random_state = 42` across splits, sampling, and models.
- **Validation strategy:** Deterministic 3-fold `GroupKFold` on the **training split only**. Every baseline model, tuned model, and PCA/LDA model is evaluated on the exact same 3 folds.
- **Selection metrics:** Lowest mean CV **RMSE** for Regression; highest mean CV **PR-AUC** (Average Precision) for Classification because cancellations are the minority class (31.37%).
- **Test-set protection:** `data/test.csv` is never loaded during EDA, tuning, threshold selection, PCA/LDA, or clustering. It is evaluated once in `step8_final_test.py`.

**Hyperparameter Search Spaces (`GridSearchCV`) and Best Found Configurations:**

| Task & Model | Search Grid | Best Parameters Found | Search Time |
|---|---|---|---:|
| **Reg. Ridge** *(tuned Linear)* | `alpha` in `{0.01, 0.1, 1, 10, 100}` | `alpha = 0.01` | 3.2 s |
| **Reg. Random Forest** (200 trees) | `max_depth` in `{20, None}`, `min_samples_leaf` in `{2, 5}`, `max_features` in `{0.3, 0.5}` | `max_depth = None`, `max_features = 0.5`, `min_samples_leaf = 2` | 18.2 s |
| **Reg. XGBoost** | `n_estimators` in `{300, 600}`, `learning_rate` in `{0.05, 0.1}`, `max_depth` in `{6, 8}` | `n_estimators = 600`, `learning_rate = 0.1`, `max_depth = 8` | 17.7 s |
| **Clf. Logistic Regression** | `C` in `{0.01, 0.1, 1, 10}`, `class_weight` in `{None, balanced}` | `C = 10`, `class_weight = balanced` | 9.6 s |
| **Clf. Random Forest** (200 trees) | `max_depth` in `{10, 20}`, `min_samples_leaf` in `{2, 5}`, `class_weight` in `{None, balanced}` | `max_depth = 20`, `min_samples_leaf = 2`, `class_weight = None` | 18.8 s |
| **Clf. XGBoost** (300 trees) | `learning_rate` in `{0.05, 0.1}`, `max_depth` in `{6, 8}`, `scale_pos_weight` in `{1, 2}` | `learning_rate = 0.05`, `max_depth = 8`, `scale_pos_weight = 1` | 13.5 s |
| **Clustering (K-Means, GMM, Agglom.)** | `k = 2..10`; GMM covariance in `{full, diag}`; Agglomerative linkage in `{ward, average, complete}` | `k = 2` across all three (highest Silhouette with smallest cluster >= 2%) | - |

*(Note: Standard OLS Linear Regression has no regularization hyperparameter, so L2-penalized Ridge serves as its tuned configuration. Full grid tables are saved in `outputs/regression/tuning_*.csv` and `outputs/classification/tuning_*.csv`.)*

---

## 6. Task A - Regression Results (Target: `ADR`)

3-fold `GroupKFold` cross-validation on **39,113 valid training bookings** (`outputs/regression/comparison.csv`):

| Model | Configuration | CV RMSE (EUR) | CV MAE (EUR) | CV MSE | CV R² | Fit Time / Fold |
|---|---|---:|---:|---:|---:|---:|
| Mean Predictor | Reference | 39.99 +/- 0.20 | 30.97 | 1,598.9 | -0.0002 | 0.14 s |
| Linear Regression | Baseline (untuned) | 22.04 +/- 0.10 | 15.59 | 485.9 | 0.6960 | 0.18 s |
| Ridge Regression | Tuned (`alpha=0.01`) | 22.04 +/- 0.10 | 15.59 | 485.9 | 0.6960 | 0.16 s |
| Random Forest | Baseline (untuned) | 18.23 +/- 0.14 | 11.35 | 332.4 | 0.7921 | 0.78 s |
| Random Forest | Tuned | 17.93 +/- 0.18 | 11.42 | 321.5 | 0.7989 | 0.73 s |
| XGBoost Regressor | Baseline (untuned) | 17.35 +/- 0.19 | 11.40 | 301.1 | 0.8116 | 0.24 s |
| **XGBoost Regressor** | **Tuned (Selected)** | **16.41 +/- 0.14** | **10.13** | **269.3** | **0.8315** | **0.98 s** |

**Interpretation:**
- Tree-based ensembles outperform linear models by more than 5.6 EUR in RMSE because hotel prices depend on non-linear combinations (arrival month combined with room type, market segment, and guest count) rather than simple additive effects.
- Ridge selected the smallest penalty (`alpha = 0.01`) with no improvement over OLS, showing that with 39,113 rows and 67 features, linear regression underfits rather than overfits.
- Hyperparameter tuning benefited **XGBoost** most, reducing RMSE from **17.35 to 16.41 EUR** (`R² = 0.8315`). Tuned XGBoost is selected and saved to `models/regression_model.joblib`.

---

## 7. Task B - Classification Results (Target: `IsCanceled`)

3-fold `GroupKFold` cross-validation on **39,827 training bookings** (cancel rate 31.37%, `outputs/classification/comparison.csv`). **`ADR` is excluded from classifier inputs** because in the live application a new booking does not have a true ground-truth `ADR` yet, avoiding train-serve mismatch. Threshold-dependent columns below use default threshold `0.50`:

| Model | Configuration | CV PR-AUC | CV ROC-AUC | Accuracy | Precision | Recall | F1-Score | Fit Time / Fold |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Prior Predictor | Reference | 0.3137 | 0.5000 | 0.6863 | 0.0000 | 0.0000 | 0.0000 | 0.16 s |
| Logistic Regression | Baseline (untuned) | 0.5729 +/- 0.0006 | 0.7365 | 0.7218 | 0.6457 | 0.2505 | 0.3609 | 0.31 s |
| Logistic Regression | Tuned | 0.5776 +/- 0.0010 | 0.7394 | 0.6552 | 0.4691 | 0.7543 | 0.5785 | 0.44 s |
| Random Forest | Baseline (untuned) | 0.5864 +/- 0.0015 | 0.7449 | 0.7226 | 0.5761 | 0.4373 | 0.4972 | 0.40 s |
| Random Forest | Tuned | 0.6281 +/- 0.0041 | 0.7737 | 0.7372 | 0.6774 | 0.3095 | 0.4248 | 0.56 s |
| XGBoost Classifier | Baseline (untuned) | 0.6235 +/- 0.0049 | 0.7700 | 0.7344 | 0.6243 | 0.3843 | 0.4757 | 0.26 s |
| **XGBoost Classifier** | **Tuned (Selected)** | **0.6289 +/- 0.0027** | **0.7742** | **0.7370** | **0.6446** | **0.3599** | **0.4619** | **0.49 s** |

**Model Selection and Decision Threshold Tuning (`threshold_search.csv`, `oof_confusion_matrices.csv`):**
- **Tuned XGBoost** achieves the highest mean CV PR-AUC (**0.6289**, ROC-AUC **0.7742**) and is saved as `models/classification_model.joblib` (with Tuned Random Forest very close at 0.6281).
- At the default 0.50 cut-off, Tuned XGBoost catches only 35.99% of cancellations. To choose a better operating threshold without touching the test set, we generated out-of-fold probabilities on the training set via `cross_val_predict` and tested thresholds from 0.10 to 0.90 (step 0.01).
- **Threshold `0.30`** maximized out-of-fold F1 (**0.6049**, Precision **0.4962**, Recall **0.7747**, OOF confusion matrix: `TN = 17,508`, `FP = 9,827`, `FN = 2,814`, `TP = 9,678`, vs. `TN = 24,856`, `FP = 2,479`, `FN = 7,996`, `TP = 4,496` at 0.50) and was saved automatically to `config.yaml`.

---

## 8. Dimensionality Reduction - PCA and LDA

Implemented in `step6_pca_lda.py` (`outputs/pca_lda/`), placing `PCA` and `LinearDiscriminantAnalysis` **inside the modeling `Pipeline`** after `build_preprocessor()` so transformations are fitted strictly on training folds:

- **Explained variance and component count (`chosen_k.json`):** Preprocessing produces **67 numerical columns**. On regression training rows, PC1 and PC2 explain 16.34% and 11.02% of variance (first 10 PCs: 74.11%); on classification rows, PC1 and PC2 explain 16.63% and 11.04% (first 10 PCs: 74.13%). Using the **95% cumulative explained variance rule**, the smallest component count reaching 95% is **`k = 24`** for both tasks (**95.15%** regression, **95.05%** classification).
- **LDA dimensionality:** For binary classification (`C = 2` classes), LDA produces at most `C - 1 = 1` discriminant axis (`n_components = 1`). LDA is not applicable to continuous regression targets.

| Task | Baseline Model | Feature Space | Primary CV Metric | Secondary Metric | Fit Time / Fold |
|---|---|---|---:|---|---:|
| Regression | Linear Regression | **Original (67 cols)** | **RMSE 22.04** | R² = 0.6960 | 0.19 s |
| Regression | Linear Regression | PCA (24 components) | RMSE 29.57 | R² = 0.4529 | 0.17 s |
| Regression | XGBoost Regressor | **Original (67 cols)** | **RMSE 17.35** | R² = 0.8116 | 0.24 s |
| Regression | XGBoost Regressor | PCA (24 components) | RMSE 22.15 | R² = 0.6932 | 0.28 s |
| Classification | Logistic Regression | **Original (67 cols)** | **PR-AUC 0.5729** | ROC-AUC = 0.7365 | 0.30 s |
| Classification | Logistic Regression | PCA (24 components) | PR-AUC 0.5280 | ROC-AUC = 0.7151 | 0.18 s |
| Classification | Logistic Regression | LDA (1 component) | PR-AUC 0.5665 | ROC-AUC = 0.7295 | 0.26 s |
| Classification | XGBoost Classifier | **Original (67 cols)** | **PR-AUC 0.6235** | ROC-AUC = 0.7700 | 0.25 s |
| Classification | XGBoost Classifier | PCA (24 components) | PR-AUC 0.5826 | ROC-AUC = 0.7407 | 0.28 s |
| Classification | XGBoost Classifier | LDA (1 component) | PR-AUC 0.5566 | ROC-AUC = 0.7231 | 0.30 s |

**Interpretation:**
- **PCA reduced accuracy across all models:** PCA keeps directions of highest *input variance* rather than target predictability. Scaled numeric features have variance 1.0 whereas rare one-hot indicators have variance `p(1 - p) <= 0.25`, so the dropped 5% variance discards predictive category flags (such as `DepositType = Non Refund`). Mixing features into linear combinations also hurts axis-aligned splits in XGBoost trees.
- **LDA vs. PCA:** Because LDA uses training-fold labels to maximize class separation, a single LDA component (`0.5665`) beat 24 PCA components (`0.5280`) for Logistic Regression and nearly matched all 67 features (`0.5729`), though collapsing 67 features into 1 linear score removed non-linear interactions needed by XGBoost (`0.5566`).
- Deployed models keep the original 67 features, while fitted PCA and LDA pipelines are saved to `models/logistic_pca.joblib` and `models/logistic_lda.joblib`.

---

## 9. Task C - Unsupervised Clustering

Implemented in `step5_clustering.py` (`outputs/clustering/`), clustering uses **36,517 unique training booking profiles** across 9 booking-time attributes describing trip planning (`LeadTime`), trip size (`TotalNights`, `TotalGuests`), agreed price level (`ADR`), prior guest history (`IsRepeatedGuest`, `PreviousCancellations`), and commercial channel (`MarketSegment`, `CustomerType`, `Meal`). **`IsCanceled` and `ReservationStatus` are never used to fit, tune, or profile clusters.**

- **Dataset & sampling:** K-Means and GMM run on all **36,517** unique training rows (Silhouette evaluated on a fixed 10,000-row sample, `random_state = 42`). Agglomerative Hierarchical Clustering and its dendrogram use a documented **5,000-row random sample** (`random_state = 42`) because pairwise distance matrices on 36,517 rows require excessive RAM.
- **Optimization criterion (`k = 2..10`):** Select the configuration with the **highest Silhouette Score** whose **smallest cluster contains at least 2% of bookings** (ties broken by lower Davies-Bouldin Index). Without the 2% floor, `average` and `complete` linkage score a misleading 0.79 Silhouette by isolating a tiny 0.14% outlier group instead of meaningful customer segments.

| Algorithm | Configuration | k | Silhouette (higher better) | Davies-Bouldin (lower better) | Smallest Cluster Share | Rows Used |
|---|---|---:|---:|---:|---:|---:|
| K-Means | Baseline (defaults, `k = 8`) | 8 | 0.1968 | 1.3909 | 1.38% | 36,517 |
| **K-Means** | **Optimized (`k = 2`)** | **2** | **0.2674** | **1.8943** | **29.88%** | **36,517** |
| GMM | Baseline (`k = 8`, `full`) | 8 | 0.0959 | 2.7306 | 1.02% | 36,517 |
| **GMM** | **Optimized (`k = 2`, `full`)** | **2** | **0.4430** | **2.0744** | **7.68%** | **36,517** |
| Agglomerative | Baseline (`ward`, `k = 2`) | 2 | 0.6135 | 1.3840 | 3.06% | 5,000 |
| **Agglomerative** | **Optimized (`ward`, `k = 2`)** | **2** | **0.6135** | **1.3840** | **3.06%** | **5,000** |

**Cluster Stability and Business Interpretation (`floor_check.csv`, `k2_vs_k3.csv`, `*_profiles.csv`, `*_pca2d.png`, `agglomerative_dendrogram.png`):**
- Testing 1%, 2%, and 5% minimum cluster floors consistently selects **`k = 2`** across algorithms (and `k = 2` beats `k = 3` on Silhouette across all three).
- **K-Means (`models/cluster_kmeans.joblib`)** produces the most actionable commercial segmentation:
  - **Cluster 0 - Planned Leisure Stays (70.1%):** Booked far in advance (mean `LeadTime` 102.3 days), longer stays (3.82 nights), larger parties (2.27 guests), higher `ADR` (119.64 EUR).
  - **Cluster 1 - Short-Notice Short Trips (29.9%):** Booked close to arrival (`LeadTime` 23.9 days), brief stays (1.94 nights), smaller parties (1.58 guests), lower `ADR` (100.42 EUR).
- **GMM and Ward Agglomerative** separate mainstream first-time OTA guests (92.3% / 96.9%, `ADR` ~117 EUR) from a smaller segment of **Returning / Corporate Guests** (7.7% / 3.1%) characterized by high repeat-guest share (0.33-0.35), prior cancellation history (0.49-0.92), and negotiated lower rates (`ADR` 75.22 / 48.32 EUR).

---

## 10. Final Model Selection, Held-Out Test Evaluation, and Time Check

Based strictly on 3-fold training CV, **Tuned XGBoost** was chosen for both supervised tasks and evaluated **once** on the held-out test set (`python step8_final_test.py`, `outputs/final/`):

**Final Test-Set Regression Performance (`9,710` valid test bookings):**

| Deployed Model | Test MAE (EUR) | Test RMSE (EUR) | Test MSE | Test R² | Training CV RMSE |
|---|---:|---:|---:|---:|---:|
| **XGBoost Regressor (Tuned)** | 9.8612 | **16.5386** | 273.5238 | **0.8259** | 16.4090 |

**Final Test-Set Classification Performance (`9,907` test bookings):**

| Deployed Model & Threshold | Test PR-AUC | Test ROC-AUC | Accuracy | Precision | Recall | F1-Score | Confusion Matrix (TN / FP / FN / TP) |
|---|---:|---:|---:|---:|---:|---:|---|
| **XGBoost (Tuned) @ 0.30 (Deployed)** | **0.6433** | **0.7816** | 0.6850 | 0.4985 | **0.7824** | **0.6089** | 4,356 / 2,445 / 676 / 2,430 |
| XGBoost (Tuned) @ 0.50 (Reference) | 0.6433 | 0.7816 | 0.7448 | 0.6698 | 0.3670 | 0.4742 | 6,239 / 562 / 1,966 / 1,140 |

Test metrics closely match cross-validation estimates (`16.54` vs. `16.41` RMSE; `0.6433` vs. `0.6289` PR-AUC; `0.6089` vs. `0.6049` F1), confirming zero overfitting to CV folds.

### 10.1 Chronological Robustness Check (`step7_time_check.py`)

Sorting training bookings by booking date (`ArrivalDate - LeadTime`), fitting on the earliest 80% of training bookings, and validating on the latest 20% (`outputs/time_check/time_check.csv`) yielded **RMSE = 29.60 EUR (`R² = 0.5792`)** for Regression and **PR-AUC = 0.4789 (`F1 = 0.5566` at 0.30)** for Classification. Because hotel room prices rose steadily from 2015 to 2017 and `ArrivalDateYear` is excluded, models trained only on older periods under-predict newer room rates, showing that deployed hotel models should be retrained periodically.

---

## 11. Data Leakage Audit

### 11.1 Feature-Level Leakage Decisions (All 31 Source Columns Audited)

| Source Column(s) | Reg. | Clf. | Clust. | Justification at Time-of-Booking Prediction Point |
|---|:-:|:-:|:-:|---|
| `ReservationStatus` | No | No | No | **Direct target leakage:** `"Canceled"` / `"No-Show"` equals `IsCanceled = 1` 100% of the time |
| `ReservationStatusDate` | No | No | No | Recorded when final status (check-out or cancellation) occurs, after the outcome |
| `AssignedRoomType` | No | No | No | Assigned at hotel check-in; canceled bookings never check in |
| `BookingChanges` | No | No | No | Cumulative counter updated after booking; early cancellations have less time to accumulate changes |
| `RequiredCarParkingSpaces` | No | No | No | Typically recorded upon arrival at check-in rather than at initial booking |
| `TotalOfSpecialRequests` | No | No | No | Requests can be added after booking up to arrival, indirectly signaling non-cancellation |
| `Country` | No | No | No | Frequently recorded or corrected from passport/ID check at check-in |
| `ArrivalDateYear` | No | No | No | Calendar year (2015-2017) does not generalize to future booking years |
| `Company` (raw ID) | `HasCompany` | `HasCompany` | No | 95.35% missing across 207 IDs; binary corporate flag is known at booking |
| `Agent` (raw ID) | Yes | Yes | No | Travel agency known at booking (rare IDs grouped < 1%); numeric ID distances are meaningless for clustering |
| `ADR` | **Target** | No | Yes | Regression target; unavailable as true ground truth when predicting cancellation for a new booking in the app |
| `IsCanceled` | No | **Target** | No | Classification target; strictly excluded from regression and unsupervised clustering |
| Booking request & prior history fields (`LeadTime`, arrival month/week/day, nights, guests, `Meal`, `MarketSegment`, `DistributionChannel`, `ReservedRoomType`, `DepositType`, `CustomerType`, `DaysInWaitingList`, `IsRepeatedGuest`, `PreviousCancellations`, `PreviousBookingsNotCanceled`) | Yes | Yes | Subset (9) | Submitted with the initial booking request or known from the guest's prior stay history before this booking |

### 11.2 Workflow & Indirect Leakage Safeguards

1. **Duplicate and group isolation:** Exact and model-input duplicates are removed, and `GroupShuffleSplit` / `GroupKFold` enforce **0 shared input groups** across train/test and across CV folds.
2. **In-fold pipeline fitting:** Imputers, scalers, one-hot rare-category cutoffs, PCA, and supervised LDA sit inside scikit-learn `Pipeline` objects so validation folds never influence fitted transformations.
3. **Out-of-fold threshold tuning:** The `0.30` threshold is selected on out-of-fold training probabilities (`cross_val_predict`), never on in-sample predictions or on `test.csv`.
4. **Strict stage separation:** `step1` isolates `data/test.csv`; `step2`–`step7` read only raw/train data; `step8_final_test.py` evaluates `test.csv` once and refuses a second run if `outputs/final/` already exists; `predict.py` and `app.py` only load saved `.joblib` pipelines.

---

## 12. End-to-End Application and Reproducibility

- **Saved reusable artifacts (`models/`, excluded from ZIP via `.gitignore`):** `regression_model.joblib`, `classification_model.joblib`, `cluster_kmeans.joblib`, `logistic_pca.joblib`, `logistic_lda.joblib`, and `allowed_values.json` (extracted strictly from `train.csv`).
- **Command-Line Interfaces (`predict.py` and `main.py`):** `python predict.py` loads the saved pipelines without retraining, validates booking inputs against `allowed_values.json` (rejecting invalid categories like `--set Meal=XYZ` or impossible numbers with exit code 1, while warning on unseen open IDs like `Agent=99999`), and outputs predicted `ADR`, cancellation probability, decision at threshold `0.30`, and inference latency in milliseconds. `python main.py <command>` runs any pipeline stage by name.
- **Streamlit Web Application (`app.py`):** Loads pipelines once into memory via `@st.cache_resource` (never retraining or writing files) and updates `ADR` and `IsCanceled` predictions live as inputs change, alongside dedicated pages for *Data and EDA*, *Regression results*, *Classification results*, *PCA and LDA*, *Clustering*, and *Final test and time check*.

**Exact Reproduction Commands:**

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run_all.py
python -m pytest tests -q
python predict.py --set LeadTime=200
streamlit run app.py
```

---

## 13. Team Contributions

| Member | Student ID | GitHub Account | Role | Owned Files, Report Sections & Commits |
|---|---|---|---|---|
| **Omar Khaled** | `23P0176` | `omar2004fox-prog` | Classification, Threshold & Leakage Audit | `step4_classification.py`, `outputs/classification/`, `config.yaml` (`threshold: 0.3`), `REPORT.md` Sections 7 & 11 (Milestone 1 setup/EDA/PCA/classification + Milestone 2 PRs #9, #10; commits `1dc472a`, `20138a6`) |
| **Abdallah Tamer** | `23P0092` | `abdallahtamer1-blip` | Data Cleaning, Features, Pipelines, Split/CV & PCA/LDA | `helpers.py`, `step1_prepare_data.py`, `outputs/data/`, `step6_pca_lda.py`, `outputs/pca_lda/`, `REPORT.md` Sections 3, 4 & 8 (Milestone 1 cleaning/features/pipelines + Milestone 2 PRs #5, #11; commits `66ffa6c`, `f641f7b`, `90522b7`, `eb9319b`, `5bff171`, `a68fa77`) |
| **Karim Magdy** | `23P0068` | `karimmagdykimo-99` | Exploratory Data Analysis & ADR Regression | `step2_eda.py`, `outputs/eda/`, `step3_regression.py`, `outputs/regression/`, `REPORT.md` Sections 2 & 6 (Milestone 1 regression baseline + Milestone 2 PRs #6, #7; commits `d28e1af`, `fcd5879`) |
| **Ahmed Ahmed Reda** | `23P0151` | `shorbagy22` | Unsupervised Clustering & Time-Based Check | `step5_clustering.py`, `outputs/clustering/`, `step7_time_check.py`, `outputs/time_check/`, `REPORT.md` Sections 9 & 10.1 (Milestone 1 clustering baseline + Milestone 2 PRs #8, #12; commits `5f42bea`, `7a01815`) |
| **Mohaned Ahmed** | `23P0093` | `mohanedtyseer05-glitch` | Skeleton, Final Test, CLI, Streamlit App, Tests & Guides | `.gitignore`, `config.yaml`, `requirements.txt`, `README.md`, `predict.py`, `examples/booking_example.json`, `app.py`, `main.py`, `run_all.py`, `step8_final_test.py`, `outputs/final/`, `tests/test_simple.py`, `DECISIONS.md`, `REQUIREMENTS_CHECKLIST.md`, `STUDY_GUIDE.md`, `REPORT.md` Sections 1, 5, 10, 12 & 13 (Day 1 skeleton + PR #13 + final verification) |
