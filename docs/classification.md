# Milestone 1 classification baseline

The model estimates whether a City Hotel (H2) booking will be canceled (`IsCanceled = 1`) at booking confirmation. It uses the team's 21 numeric and eight categorical features, including the agreed ADR and the two special-request features pending confirmation of their timing.

## How to run

From the repository root, using the project environment:

```text
python -m src.classification.logistic_baseline
python -m pytest tests/test_classification.py
```

The run writes five CSV tables and three figures under `outputs/classification/`. The fitted pipeline is saved as `artifacts/logistic_regression_baseline.pkl` and stays local under the repository's ignore rule. Keep `eval_test=False` for Milestone 1.

## Data flow

| Team function | Rows | What happens |
| --- | ---: | --- |
| `load()` | 79,330 | Read H2, normalize text and missing tokens, and apply schema types. |
| `clean_common(verbose=False)` | 53,274 | Remove exact duplicates and zero-guest bookings before splitting. |
| `add_features()` | 53,274 | Compute row-level features such as total nights, total guests, and the special-request flag. |
| `split_data(..., task="classification", test_size=0.20, random_state=42)` | 42,619 train / 10,655 test | Select the team predictors with `get_feature_lists("classification")` and stratify the split by cancellation. The training cancellation rate is 30.10%. |
| `get_cv_splitter("classification", n_splits=5, random_state=42)` | 42,619 train | Split the training partition into five stratified folds. Each row serves as validation once. |
| `get_pipeline_for_task("classification")` | 42,619 train across CV | Refit preprocessing on each fold's fitting rows and transform its validation rows with that fit. The final baseline refits preprocessing and logistic regression on all 42,619 training rows. |

## Baseline results

The prior dummy uses each fitting fold's class frequencies and predicts the majority class. Logistic regression uses default regularization and a 2,000-iteration cap for convergence. The validation columns report the mean ± sample standard deviation across the five folds. PR-AUC is average precision, and the full-train column reports in-sample scores.

| Metric | Prior dummy, CV | Logistic regression, CV | Logistic regression, full train |
| --- | ---: | ---: | ---: |
| Accuracy | 0.6990 ± 0.0001 | 0.7792 ± 0.0056 | 0.7801 |
| Precision | 0.0000 ± 0.0000 | 0.6950 ± 0.0158 | 0.6967 |
| Recall | 0.0000 ± 0.0000 | 0.4750 ± 0.0086 | 0.4768 |
| F1 | 0.0000 ± 0.0000 | 0.5643 ± 0.0100 | 0.5662 |
| ROC-AUC | 0.5000 ± 0.0000 | 0.7852 ± 0.0038 | 0.7867 |
| PR-AUC | 0.3010 ± 0.0001 | 0.6483 ± 0.0099 | 0.6494 |

### Out-of-fold confusion matrix at threshold 0.5

| Actual booking outcome | Predicted kept | Predicted canceled |
| --- | ---: | ---: |
| Kept (`IsCanceled = 0`) | 27,115 | 2,676 |
| Canceled (`IsCanceled = 1`) | 6,735 | 6,093 |

With about 30% of bookings canceled, the dummy reaches 69.90% accuracy while missing every cancellation. At a 0.5 cutoff, about 69.5% of the bookings flagged by logistic regression actually canceled, and the model caught 47.5% of all cancellations. It missed 6,735 cancellations, more than the 6,093 it caught. The out-of-fold ROC and precision–recall plots use a diagonal ROC chance line and a precision–recall chance line at the training prevalence.

The largest coefficients by absolute value are `DepositType_Non Refund` (+2.2775), `DepositType_No Deposit` (−2.1258), `Agent_28` (−1.6204), and `Agent_9` (+1.4876). Positive coefficients raise fitted cancellation log-odds with the other encoded inputs held fixed. A numeric coefficient corresponds to a one-standard-deviation increase after imputation. Each categorical coefficient multiplies its one-hot indicator, so comparisons between categories in the same field use the difference in their coefficients. These are associations in the fitted model.

## Preliminary leakage audit

| Excluded columns | Reason |
| --- | --- |
| `IsCanceled` | It is the label the model predicts. |
| `ReservationStatus`, `ReservationStatusDate` | The final status reveals the outcome, and its timestamp is recorded when the status is set. |
| `AssignedRoomType` | Actual room assignment can reflect changes through check-in. The team set uses `ReservedRoomType`. |
| `BookingChanges` | The cumulative count can include changes after confirmation. |
| `RequiredCarParkingSpaces`, `Country` | The team treats these as check-in variables because their recorded values may only become available or be verified then. |

All three runs below use the same training indices, the same five validation folds and the same logistic regression settings. The second row drops both `TotalOfSpecialRequests` and `HasSpecialRequests`. The leaky row adds `BookingChanges`, `RequiredCarParkingSpaces`, `AssignedRoomType`, and `Country` to the team set for this comparison only.

| Feature set | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Team (used) | 0.7792 ± 0.0056 | 0.6950 ± 0.0158 | 0.4750 ± 0.0086 | 0.5643 ± 0.0100 | 0.7852 ± 0.0038 | 0.6483 ± 0.0099 |
| Without special requests | 0.7337 ± 0.0037 | 0.6600 ± 0.0179 | 0.2380 ± 0.0092 | 0.3498 ± 0.0112 | 0.7457 ± 0.0014 | 0.5724 ± 0.0060 |
| Leaky | 0.7838 ± 0.0034 | 0.6843 ± 0.0103 | 0.5235 ± 0.0068 | 0.5932 ± 0.0053 | 0.8362 ± 0.0032 | 0.6802 ± 0.0067 |

Adding the check-in columns raises ROC-AUC from 0.7852 to 0.8362. Removing the special-request features lowers PR-AUC from 0.6483 to 0.5724 and roughly halves recall at the fixed threshold. The timing of these requests matters for interpreting the baseline.

**Open question for the team.** Does H2's `TotalOfSpecialRequests` reflect requests already recorded at booking confirmation, or can the count change afterward? The same timing applies to `HasSpecialRequests`, which is derived from that count.

## Separation of training, validation, and test

Common filtering removes exact duplicates before splitting, and feature engineering uses each row's inputs independently. The team feature lists select predictors separately from the target. Numeric median imputation and scaling, categorical missing-value handling, and one-hot encoding with rare-category grouping all sit in the pipeline's `prep` step. Each CV fit learns these settings from its fitting fold. The out-of-fold probabilities come from models that held the corresponding rows out during fitting. Both the leakage audit and final full-train fit use the training partition. The 10,655-row test partition stays reserved for Milestone 2.

## Milestone 2 plan

1. Confirm the timing of special requests and finalize the feature set for booking confirmation.
2. Compare logistic regression, k-nearest neighbors, and a random forest ensemble. Tune hyperparameters on stratified training CV.
3. Compare the selected pipelines with and without PCA and supervised LDA. Fit each dimensionality reduction step inside the CV pipeline after `prep`.
4. Choose the model using training CV, with average precision as the primary metric and threshold-level precision and recall to guide the cutoff. Refit the chosen pipeline on the full training split, freeze the cutoff, and evaluate once on the reserved test split.
