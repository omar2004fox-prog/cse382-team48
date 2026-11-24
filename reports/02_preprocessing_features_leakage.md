# Section 2: Data Preprocessing, Feature Engineering & Leakage Audit

**Author:** Abdallah Tamer (`abdallahtamer1-blip`)  
**Assigned Task:** Preprocessing, Features & Leakage Audit  
**Dataset:** City Hotel (`H2.csv` — 79,330 bookings, 31 variables)  

---

## 1. Executive Summary & Objective

The objective of this stage is to construct a production-grade, modular, and leak-free data preparation foundation for the entire machine learning lifecycle. The baseline models for **Regression** (Karim Magdy), **Classification** (Ahmed Ahmed Reda), and **Clustering** (Mohanned Ahmed) directly consume the transformed feature matrices and preprocessing artifacts generated here.

This module guarantees:
1. **Complete reproducibility** across all experiments using fixed random seeds (`random_state=42`).
2. **Strict separation of training and test sets**, with all data-dependent preprocessing transformers fitted *exclusively* on training folds.
3. **Formal elimination of all direct and indirect target leakage** based on verified booking lifecycle timing.
4. **Serialization of reusable pipeline artifacts** saved to `artifacts/` for live inference without retraining.

---

## 2. Row-Level Data Cleaning & Justifications

Cleaning is divided into **Universal Cleaning** (applied prior to splitting across all tasks) and **Task-Specific Cleaning** (applied for ADR regression).

### 2.1 Universal Cleaning Rules (`clean_common`)
* **Exact Duplicate Removal:**  
  * The raw dataset contains 25,902 exact duplicate rows across all 31 columns.
  * *Justification:* Because the dataset lacks unique reservation IDs, identical duplicate rows represent repeated record entries. If duplicates were retained during a random split, identical copies would inevitably land in both the training set and the test set, creating catastrophic direct evaluation leakage (inflating generalization performance). Dropping duplicates leaves 53,428 unique records.
* **Zero-Guest Anomaly Removal:**  
  * 154 unique rows have $\text{Adults} + \text{Children} + \text{Babies} = 0$.
  * *Justification:* A reservation with zero human occupants cannot physically occupy a room, generate genuine hotel stay demand, or represent valid guest behavior. These rows represent administrative placeholders or aborted booking attempts and are removed, leaving **53,274 valid rows**.

### 2.2 Task-Specific Cleaning for Regression (`clean_for_regression`)
* **Non-Positive ADR Exclusion ($\text{ADR} \le 0$):**  
  * 919 records have an ADR of 0.00 EUR or negative values (e.g., -6.38 EUR).
  * *Justification:* Zero and negative ADR entries represent complimentary rooms, staff stays, loyalty award redemptions, or accounting credit adjustments. Including them in an Average Daily Rate pricing model severely distorts linear and non-linear regression loss functions.
* **Zero-Night Stay Exclusion ($\text{TotalNights} = 0$):**  
  * 34 records have 0 weekend nights and 0 week nights. A booking with no overnight stay has an undefined room rate structure.
* **Extreme ADR Outlier Trimming ($\text{ADR} > 1,000$ EUR):**  
  * One extreme record has $\text{ADR} = 5,400.00$ EUR (with all other values in the dataset falling below 500 EUR).
  * *Justification:* A rate of 5,400 EUR in an urban hotel represents a known clerical data entry error (e.g., entering the entire group multi-night total into the daily rate field). Under Mean Squared Error (MSE), a single 5,400 residual squared produces a gradient of over $2.8 \times 10^7$, dominating the optimization and degrading predictive accuracy across standard bookings.
* **Regression Dataset Size:** **52,320 rows**.

---

## 3. Missing Value Handling & Imputation Strategy

The raw dataset exhibits missing values in four columns:

| Variable | Raw Missing Count | Data Type | Semantics & Imputation Strategy |
|---|---|---|---|
| `Children` | 4 (0.005%) | Numeric / Count | Imputed with **median ($0$)**. Four missing values are trivial; guests without specified children almost universally traveled without children. |
| `Country` | 24 (0.03%) | Categorical / Origin | Imputed with constant category **`"None"`** (unknown nationality). |
| `Agent` | 8,131 (10.25%) | Identifier / Categorical | Missingness is structurally informative: it indicates a direct booking without a travel agency. Imputed with **`"None"`** as a distinct categorical level, and accompanied by the binary feature `HasAgent`. |
| `Company` | 75,641 (95.35%) | Identifier / Categorical | Missingness indicates an individual (non-corporate) booking. High cardinality and 95%+ sparsity make the raw ID uninformative; imputed with **`"None"`** and captured via the binary indicator `HasCompany`. |

---

## 4. Derived Feature Engineering (`add_features`)

All engineered features are strictly deterministic, calculated row-wise, and available at the initial booking point without target dependencies:

1. **`TotalNights`**: $\text{StaysInWeekendNights} + \text{StaysInWeekNights}$  
   *Captures total planned stay duration, providing stronger linear pricing and cancellation correlation than separate weekend/weekday components.*
2. **`TotalGuests`**: $\text{Adults} + \text{Children} + \text{Babies}$  
   *Directly determines room capacity requirements and per-room pricing brackets.*
3. **`HasAgent`**: $\mathbb{I}(\text{Agent} \neq \text{NULL})$  
   *Binary indicator distinguishing agency-mediated reservations from direct customer bookings.*
4. **`HasCompany`**: $\mathbb{I}(\text{Company} \neq \text{NULL})$  
   *Binary indicator isolating corporate negotiated account bookings.*
5. **`IsFamily`**: $\mathbb{I}(\text{Children} > 0 \lor \text{Babies} > 0)$  
   *Binary flag capturing distinct family travel demand patterns, room requirements, and seasonal sensitivity.*
6. **`HasSpecialRequests`**: $\mathbb{I}(\text{TotalOfSpecialRequests} > 0)$  
   *Binary engagement signal; guests making special requests exhibit substantially lower cancellation rates.*
7. **`IsWeekendOnly`**: $\mathbb{I}(\text{StaysInWeekendNights} > 0 \land \text{StaysInWeekNights} = 0)$  
   *Identifies leisure weekend getaway travelers versus weekday business or extended travelers.*

---

## 5. Reusable Preprocessing Pipeline Architecture

Implemented via `scikit-learn.compose.ColumnTransformer` and `scikit-learn.pipeline.Pipeline`:

```mermaid
graph TD
    Raw[Raw Input Features] --> Split{Column Type}
    
    subgraph Numeric Pipeline
        Split -->|Numeric Features| ImpNum[SimpleImputer: strategy='median']
        ImpNum --> Scale[StandardScaler: zero mean, unit variance]
    end
    
    subgraph Categorical Pipeline
        Split -->|Categorical Features| StrNorm[FunctionTransformer: string normalization]
        StrNorm --> ImpCat[SimpleImputer: strategy='constant', fill_value='None']
        ImpCat --> OHE["OneHotEncoder: min_frequency=0.01, handle_unknown='infrequent_if_exist'"]
    end
    
    Scale --> Concat[Feature Union / Output Matrix]
    OHE --> Concat
```

### Key Technical Safeguards:
- **Infrequent Category Grouping (`min_frequency=0.01`):** Categories representing less than 1% of the training distribution are collapsed into an `infrequent_sklearn` bin. This prevents high-cardinality explosion (e.g. dozens of rare travel agents) and eliminates zero-variance dummy columns.
- **Out-of-Vocabulary Safety (`handle_unknown="infrequent_if_exist"`):** When unseen agent codes or countries appear during testing or production inference, the pipeline maps them safely to the infrequent bin rather than raising an execution exception.
- **Strict Pipeline Serialization:** Fitted pipelines are persisted to `artifacts/preprocessor_{task}.pkl` via `save_preprocessor()` and restored via `load_preprocessor()`, guaranteeing identical transformations at test/inference time without retraining.

---

## 6. Train / Validation / Test Splitting Strategy

- **Test Set Reservation:** An untouched **20% holdout test set** is isolated using `random_state=42`. It is strictly sequestered from all preprocessing fitting and baseline tuning.
- **Stratified Splitting for Classification:** For `IsCanceled`, `train_test_split(..., stratify=y)` ensures identical cancellation ratios ($\approx 37.1\%$ canceled in the cleaned dataset) across training and testing partitions.
- **K-Fold Protocol for Modeling:** Downstream modeling employs 5-Fold Cross-Validation (`StratifiedKFold` for classification, `KFold` for regression) fitted within training folds to guide model selection.

---

## 7. Formal Leakage Audit (Mandatory Requirement)

Data leakage occurs when information from outside the training dataset or from future points in the business lifecycle is inadvertently fed to the model, producing artificially inflated evaluation metrics that collapse in production.

### 7.1 Lifecycle Prediction Points

```mermaid
flowchart LR
    BP["1. Booking Request (Quotation)"] --> BC["2. Booking Confirmation"] --> CI["3. Hotel Check-In / Arrival"] --> CO["4. Final Resolution (Checkout / Cancel)"]
    
    BP -.->|Prediction Point: ADR Regression| BP
    BC -.->|Prediction Point: IsCanceled Classification| BC
    BC -.->|Analysis Point: Unsupervised Clustering| BC
```

1. **Regression Prediction Point (Pricing Quotation):**  
   Occurs when a prospective guest requests room rates. Only requested dates, party composition, room type, and channel are known.
2. **Classification Prediction Point (Booking Confirmation):**  
   Occurs when the reservation is finalized in the PMS. Agreed ADR is locked.
3. **Clustering Analysis Point (Customer Profiling):**  
   Discovers natural customer segments strictly from booking-time demand patterns without any hindsight of whether the customer canceled or completed the stay.

---

### 7.2 Variable-by-Variable Leakage Audit Matrix

| Variable | Status | Reg. (ADR) | Clf. (IsCanceled) | Clustering | Justification & Risk Analysis |
|---|---|:---:|:---:|:---:|---|
| `ReservationStatus` | **FORBIDDEN** | ❌ Exclude | ❌ Exclude | ❌ Exclude | **Fatal Target Leakage.** Contains `'Check-Out'`, `'Canceled'`, `'No-Show'`. Using this gives 100% artificial accuracy because `'Canceled'` perfectly defines `IsCanceled == 1`. Must be dropped from all tasks. |
| `ReservationStatusDate` | **FORBIDDEN** | ❌ Exclude | ❌ Exclude | ❌ Exclude | **Temporal Leakage.** Records the exact date when the last status change occurred (e.g., date of cancellation or checkout). Leaks both the occurrence and timing of the outcome. |
| `AssignedRoomType` | **FORBIDDEN** | ❌ Exclude | ❌ Exclude | ❌ Exclude | **Check-in Timing Leakage.** Assigned room is determined upon arrival/check-in based on hotel inventory. At booking time, only `ReservedRoomType` is known. Using assigned room leaks operational upgrades and check-in status. |
| `BookingChanges` | **FORBIDDEN** | ❌ Exclude | ❌ Exclude | ❌ Exclude | **Lifecycle Accumulator Leakage.** This counter increments throughout the reservation lifespan up until check-in or cancellation. Bookings canceled early have artificially fewer changes, leaking duration-to-cancellation. |
| `RequiredCarParkingSpaces` | **FORBIDDEN** | ❌ Exclude | ❌ Exclude | ❌ Exclude | **Arrival-Time Indicator.** In urban hotels, car parking spaces are requested/assigned when the guest drives onto the property. Canceled bookings almost never register parking spaces ($\approx 0\%$), leaking arrival status. |
| `Country` | **EXCLUDED** | ❌ Exclude | ❌ Exclude | ❌ Exclude | **Post-Booking Verification.** Guest nationality is frequently collected or verified from passport/ID only at front-desk registration. |
| `ArrivalDateYear` | **EXCLUDED** | ❌ Exclude | ❌ Exclude | ❌ Exclude | **Temporal Overfitting Risk.** Not direct leakage, but encoding the raw calendar year (2015, 2016, 2017) causes tree models to split on historical years that cannot generalize to future deployment years. Seasonality is preserved via `ArrivalDateMonth` and `ArrivalDateWeekNumber`. |
| `ADR` | **TARGET / CONDITIONAL** | **TARGET** | ✅ Include | ✅ Include | In Regression, `ADR` is the prediction target. In Classification, agreed room rate is known at confirmation and strongly impacts price sensitivity and cancellation risk. In Clustering, price tier is a core segmentation dimension. |
| `DepositType` | **MONITORED** | ✅ Include | ✅ Include | ❌ Exclude | In the raw data, `Non Refund` has a near-100% cancellation rate due to wholesale group tour operator practices. We retain it as a valid booking contract feature, but flag it for ablation testing in Milestone 2. |
| `IsCanceled` | **TARGET / FORBIDDEN** | ❌ Exclude | **TARGET** | ❌ Exclude | Target for classification. Must never appear as an input in regression or clustering. |

---

## 8. Verification & Test Suite Execution

A comprehensive test suite was implemented in `tests/test_preprocessing.py` and executed using `pytest`:

```
tests/test_preprocessing.py::test_clean_common PASSED                    [ 20%]
tests/test_preprocessing.py::test_clean_for_regression PASSED            [ 40%]
tests/test_preprocessing.py::test_feature_engineering PASSED             [ 60%]
tests/test_preprocessing.py::test_pipeline_fit_and_transform PASSED      [ 80%]
tests/test_preprocessing.py::test_split_data PASSED                      [100%]
============================== 5 passed in 2.24s ==============================
```

### CLI Verification (`main.py preprocess`):
```
python main.py preprocess --task all
```
- **Regression:** 52,320 rows $\rightarrow$ Train: 41,856 rows, Test: 10,464 rows $\rightarrow$ Preprocessed shape: `(41856, 69)`. Artifact: `artifacts/preprocessor_regression.pkl`.
- **Classification:** 53,274 rows $\rightarrow$ Train: 42,619 rows, Test: 10,655 rows $\rightarrow$ Preprocessed shape: `(42619, 69)`. Artifact: `artifacts/preprocessor_classification.pkl`.
- **Clustering:** 53,274 rows $\rightarrow$ Train: 42,619 rows, Test: 10,655 rows $\rightarrow$ Preprocessed shape: `(42619, 21)`. Artifact: `artifacts/preprocessor_clustering.pkl`.
