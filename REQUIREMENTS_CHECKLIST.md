# Requirements checklist

Sources read: `../Project/CSE382_Project_Description_Milestones.pdf` (the brief, sections 2-21),
the old `README.md`, `reports/FINAL_REPORT.md`, `REQUIREMENTS_CHECK.md`, `config.yaml`, `src/`,
`app/`, `tests/`, and the owner's rebuild instructions (rules 1-8, bonuses, tests, audit).

The "where / evidence / status" columns are filled in during the final audit (bottom of this file).

## A. Requirements list

| # | Requirement | Source |
|---|---|---|
| 1 | Use H2.csv only (79,330 rows, 31 columns), no merge with H1; verify the shape | brief 2-3 |
| 2 | Keep the source column labels (or document a mapping) | brief 4, 21 |
| 3 | Python, allowed libraries, not notebook-based, modular, runnable by CLI or GUI | brief 5 |
| 4 | Fixed random seeds (random_state = 42 everywhere) | brief 5, owner |
| 5 | Inspect dimensions, types, duplicates, missing values, unusual values, cardinality, ranges | brief 6 |
| 6 | EDA plots and summary statistics; skewed variables and outliers | brief 6 |
| 7 | Cleaning and de-duplication (exact duplicates, impossible rows) | brief 6, old report 3 |
| 8 | Justified missing-value strategy | brief 6 |
| 9 | Categorical encoding; scaling where needed | brief 6 |
| 10 | Justified, reproducible derived features | brief 6 |
| 11 | Train/test strategy + cross-validation (grouped, so duplicates never cross) | brief 6, owner |
| 12 | Pipelines so preprocessing is applied the same way everywhere | brief 6 |
| 13 | Regression of ADR: justified predictors and prediction point (time of booking) | brief 7 |
| 14 | Regression: at least 3 models, each baseline AND tuned (Linear/Ridge, Random Forest, XGBoost) | brief 7, 11 |
| 15 | Regression metrics: MAE, MSE/RMSE, R2; CV used for selection; final test result | brief 7 |
| 16 | Classification of IsCanceled: prediction point and consistent features | brief 8 |
| 17 | Classification: at least 3 models, each baseline AND tuned (Logistic, Random Forest, XGBoost) | brief 8, 11 |
| 18 | Classification metrics: accuracy, precision, recall, F1, confusion matrix, ROC-AUC, PR-AUC, CV, final test | brief 8 |
| 19 | The classifier does NOT use ADR (same features in training and prediction) | owner rule 2 |
| 20 | Threshold chosen on out-of-fold training probabilities (0.10-0.90, step 0.01, best F1), saved table, written to config.yaml, used and shown by CLI and app | owner rule 3 |
| 21 | PCA on the prepared numeric representation; explained variance; justified number of components | brief 9 |
| 22 | At least 2 supervised models with vs without PCA | brief 9 |
| 23 | LDA on classification; original vs PCA vs LDA for at least one classifier | brief 9 |
| 24 | PCA/LDA inside the pipeline (fitted on training folds only) | brief 9 |
| 25 | Clustering: 3 algorithms (K-Means, Agglomerative, GMM), baseline AND optimized | brief 10, 11 |
| 26 | Clustering: justified variables, categorical handling, scaling/transform | brief 10 |
| 27 | Clustering: investigate number of clusters; silhouette and Davies-Bouldin | brief 10 |
| 28 | Clustering: "smallest cluster >= X%" rule, with k shown for X = 1%, 2%, 5% and a k = 2 vs k = 3 table | owner rule 4 |
| 29 | Clustering: 2D (PCA) plot, dendrogram, interpretation of clusters | brief 10 |
| 30 | Clustering: documented sample for hierarchical; K-Means on the full training data | brief 10 |
| 31 | Clustering is unsupervised: no outcome used to build, choose or describe clusters | brief 10, 11 |
| 32 | Hyperparameter tuning for every supervised model; search space and metric documented; best configuration stored | brief 11 |
| 33 | At least one ensemble/boosting model | brief 11 |
| 34 | Test set never used to choose anything (model, features, threshold, k); scored once | brief 11, 21, owner |
| 35 | Consistent protocol; record preprocessing, features, hyperparameters, CV results, test results, training time | brief 12 |
| 36 | Baseline and tuned results for every model; comparison across families; stated selection rule | brief 12 |
| 37 | Time-based robustness check inside the training data (booking date, 80/20, groups kept together), compared with CV | owner rule 5, old report 10.2 |
| 38 | Leakage audit: risks for regression, classification, clustering; why each feature is valid; separation of stages | brief 16 |
| 39 | Saved pipelines (preprocessing + model) as artifacts; inference loads them, never retrains | brief 5, 13 |
| 40 | Models are created by step3/step4 from training data only, so predict.py and the app work before step8; clear message if missing | owner rule 1 |
| 41 | CLI that predicts ADR and cancellation probability | brief 13, owner |
| 42 | Streamlit app: dataset info and analysis, load artifacts, model comparison, tuning results, ADR prediction, cancellation prediction, clustering results, selected model and evaluation | brief 13 |
| 43 | The app never trains and never writes to outputs/ | owner rule 7 |
| 44 | Bonus 1: CLI + web app with clear validation messages (validate_input: fixed columns rejected with allowed list from training data; open columns warn; impossible numbers rejected; CLI exits with error; app shows error and no prediction) | owner bonus, rule 6 |
| 45 | Bonus 2: real-time prediction (no submit button, updates on change, models loaded once with st.cache_resource, time in ms shown) | owner bonus |
| 46 | Tests: validate_input rejects Meal=XYZ; classifier features exclude ADR; threshold read from config; predict.py works for a valid example; app Predict page runs (AppTest) | owner |
| 47 | Reproducible from scratch: run_all.py on a fresh copy rebuilds every model and result by following README.md | owner rule 1, brief 5, 17 |
| 48 | Keep tuning small (each step a few minutes; shrink if > 15 min) | owner rule 8 |
| 49 | README with setup and exact run commands; requirements.txt | brief 17 |
| 50 | Report with every section of the old report (problem, data, cleaning/split, features, protocol/tuning, regression, classification, PCA/LDA, clustering, final selection and test, leakage audit, application, changes, reproducibility, team, limitations); numbers only from new output files; states the code was rebuilt | brief 17, owner |
| 51 | Report and README: member contributions, team roles, commit SHA as TODO | brief M2, owner |
| 52 | No hard-coded predictions | brief 21 |
| 53 | Code-style rules of the beginner-ml skill (no classes, short functions, simple Python, comments) | owner skill |
| 54 | STUDY_GUIDE.md and DECISIONS.md | owner |

## B. Models and metrics the old project used (kept in the new version)

| Task | Models | Metrics | Selection rule |
|---|---|---|---|
| Regression (ADR) | Linear Regression (baseline) / Ridge (tuned), Random Forest, XGBoost | MAE, MSE, RMSE, R2, fit time | lowest mean CV RMSE |
| Classification (IsCanceled) | Logistic Regression, Random Forest, XGBoost | accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, fit time | highest mean CV PR-AUC |
| Clustering | K-Means, Agglomerative (Ward/average/complete, 5,000-row sample), GMM (full/diag) | silhouette, Davies-Bouldin, smallest cluster %, GMM BIC | highest silhouette among settings whose smallest cluster >= 2% |
| PCA / LDA | PCA (k for 95% variance) with Linear + XGBoost regression, Logistic + XGBoost classification; LDA (1 component) with Logistic + XGBoost | same as the task | report only |

## C. Final audit (2026-12-12)

What was run: (1) `python run_all.py` from an empty state (no outputs, models or splits), exit 0,
all 8 steps in 177.6 s (`run_all_log.txt`); (2) `python -m pytest tests -q` → 7 passed; (3) CLI with
a valid, a missing, an unseen and an invalid input; (4) Streamlit `AppTest` drive of the app plus a
real `streamlit run` (health "ok", HTTP 200); (5) reproducibility: a copy of `new_version/` without
outputs, models, train/test and H2.csv, set up exactly as README.md says (new venv,
`pip install -r requirements.txt`, `python run_all.py`): H2.csv downloaded, everything rebuilt,
`predict.py` works, 7 tests pass, 34 output tables match the main run (only one Random Forest
score differs in the 4th decimal, DECISIONS D39); (6) every number in REPORT.md checked against the
output files by a script (only non-results remain: citation year, section numbers, the 80/20 design,
"200 trees", Python 3.13); (7) this table.

Status: ✅ met · TODO = only the team can fill it in.

| # | Requirement | Where it is met (file → function) | Evidence | Status |
|---|---|---|---|---|
| 1 | H2 only, verified shape | `helpers.load_raw_data`, `step1.check_raw_data` | `outputs/data/data_check.csv` (79,330 / 31 / 2015 / 2017, all passed) | ✅ |
| 2 | Source labels kept | `helpers.py` column lists use the source names | REPORT §2 | ✅ |
| 3 | Python, allowed libraries, modular, CLI + GUI, no notebook | step scripts, `predict.py`, `app.py`; `requirements.txt` | style check (scratch script): only allowed imports | ✅ |
| 4 | Seeds fixed | `random_state=42` in every model, split, sample; `GroupKFold` has no randomness | `config.yaml`; repro test gave the same tables | ✅ |
| 5 | Inspect types, duplicates, missing, unusual values, cardinality, ranges | `step2.column_overview`, `unusual_values`, `numeric_summary` | `outputs/eda/column_overview.csv`, `unusual_values.csv`, `numeric_summary.csv` | ✅ |
| 6 | EDA plots, skew, outliers | `step2.plot_*` | 8 PNGs in `outputs/eda/` (histograms, boxplots, raw vs log, correlation, …) | ✅ |
| 7 | Cleaning and de-duplication | `helpers.clean_data` | `outputs/data/row_counts.csv` (79,330 → 49,734) | ✅ |
| 8 | Missing-value strategy | `helpers.build_preprocessor` (median / "None") | REPORT §4.2; CLI "missing Children" case | ✅ |
| 9 | Encoding and scaling | `build_preprocessor`, `build_cluster_preprocessor` | REPORT §4.2; 67 columns after preprocessing (`chosen_k.json`) | ✅ |
| 10 | Derived features | `helpers.add_features` | REPORT §4.1 | ✅ |
| 11 | Grouped train/test + CV | `helpers.make_group_ids`, `step1.grouped_split`, `helpers.make_cv` | `row_counts.csv`: 0 groups in both train and test | ✅ |
| 12 | Pipelines | `helpers.make_pipeline`, `step6.build` | every saved model is a `Pipeline` (`models/*.joblib`) | ✅ |
| 13 | Regression predictors / prediction point | `helpers.NUMERIC_FEATURES`, `CATEGORICAL_FEATURES` | REPORT §1, §11.2 | ✅ |
| 14 | 3 regression models, baseline and tuned | `step3.baseline_models`, `tuning_grids`, `run_baselines`, `run_tuning` | `outputs/regression/comparison.csv` (6 rows + reference) | ✅ |
| 15 | MAE, MSE/RMSE, R²; CV selection; test | `step3.choose_and_fit`, `step8.test_regression` | `comparison.csv`, `selected_model.json`, `outputs/final/test_regression.csv` | ✅ |
| 16 | Classification prediction point and features | same feature lists (no ADR) | REPORT §7, §11.2 | ✅ |
| 17 | 3 classification models, baseline and tuned | `step4.baseline_models`, `tuning_grids` | `outputs/classification/comparison.csv` | ✅ |
| 18 | Accuracy, precision, recall, F1, confusion matrix, ROC-AUC, PR-AUC, CV, test | `step4.SCORING`, `save_confusion_matrices`, `step8.test_classification` | `comparison.csv`, `oof_confusion_matrices.csv`, `oof_roc_pr.png`, `outputs/final/test_classification.csv`, `test_confusion_matrix.png` | ✅ |
| 19 | Classifier without ADR | `helpers.FEATURES` (no ADR) | test `test_classifier_does_not_use_adr` (checks the saved model's `feature_names_in_`) | ✅ |
| 20 | Threshold on OOF training probabilities, saved, in config, used and shown | `step4.choose_threshold`, `threshold_table`, `write_threshold_to_config`; `predict.predict_booking`; `app.show_prediction` | `threshold_search.csv` / `.png`; `config.yaml` `threshold: 0.3`; test `test_threshold_is_read_from_config`; CLI and app show "threshold 0.30" | ✅ |
| 21 | PCA, explained variance, justified k | `step6.explained_variance`, `choose_components` | `chosen_k.json` (k = 24, 95%), `explained_variance_*.csv/png` | ✅ |
| 22 | ≥ 2 models with vs without PCA | `step6.regression_combinations`, `classification_combinations` | `outputs/pca_lda/comparison.csv` (4 models) | ✅ |
| 23 | LDA; original vs PCA vs LDA | `step6.classification_combinations` | `comparison.csv` (Logistic and XGBoost × 3) | ✅ |
| 24 | PCA/LDA inside the pipeline | `step6.build` | `models/logistic_pca.joblib`, `logistic_lda.joblib` | ✅ |
| 25 | 3 clustering algorithms, baseline and optimized | `step5.run_baselines`, `search`, `fit_optimized` | `outputs/clustering/comparison.csv` | ✅ |
| 26 | Clustering variables, categorical handling, scaling | `helpers.CLUSTER_*`, `build_cluster_preprocessor` | REPORT §9 | ✅ |
| 27 | Number of clusters; silhouette and DB | `step5.search`, `score_labels`, `plot_search` | `search.csv`, `*_search.png` | ✅ |
| 28 | Floor rule, 1/2/5% check, k = 2 vs 3 | `step5.choose_setting`, `floor_check`, `k2_vs_k3` | `floor_check.csv`, `k2_vs_k3.csv` | ✅ |
| 29 | 2D plot, dendrogram, interpretation | `step5.plot_pca_2d`, `plot_dendrogram`, `profile` | `*_pca2d.png`, `agglomerative_dendrogram.png`, `*_profiles.csv`, REPORT §9 | ✅ |
| 30 | Sample for hierarchical; K-Means on full data | `step5.prepare_cluster_data` | `comparison.csv` rows_used 5,000 vs 36,517 | ✅ |
| 31 | Unsupervised, no outcome | `CLUSTER_COLUMNS` (no IsCanceled), `profile` (no cancel rate) | REPORT §9, §11.3 | ✅ |
| 32 | Tuning for all supervised models; search space and metric; best config stored | `tuning_grids`, `helpers.grid_search` | `tuning_*.csv` (every candidate), `best_params` column, REPORT §5 | ✅ |
| 33 | Ensemble / boosting model | Random Forest, XGBoost | `comparison.csv` | ✅ |
| 34 | Test set never used to choose; scored once | steps 3-7 call `load_train_test` but use only `train`; `step8.main` refuses a second run | step 8 message "already scored"; REPORT §11.3 | ✅ |
| 35 | Consistent protocol; record config, CV, test, training time | same `make_cv` folds everywhere; `fit_seconds_per_fold`, `search_seconds` columns | `comparison.csv` files, `selected_model.json`, `test_*.csv` | ✅ |
| 36 | Baseline + tuned for every model; family comparison; stated rule | step 3, 4, 5 | three `comparison.csv` files; rule in `selected_model.json` | ✅ |
| 37 | Time-based check | `step7.split_by_time`, `check_regression`, `check_classification` | `outputs/time_check/time_check.csv` | ✅ |
| 38 | Leakage audit | REPORT §11 (risks per task, column table, stage separation) | `leakage_reservation_status.csv`, `row_counts.csv` | ✅ |
| 39 | Saved pipelines; inference loads, never retrains | `predict.load_models`, `app.get_models` (`st.cache_resource`) | `models/*.joblib`; AppTest: no files changed | ✅ |
| 40 | Models made by step3/4 on train; message if missing | `step3.main`, `step4.main`; `predict.models_exist`, `MISSING_MESSAGE` | repro test: before any step, `predict.py` printed "Model not found. Run step3_regression.py and step4_classification.py first." (exit 1) | ✅ |
| 41 | CLI predicts ADR and cancellation probability | `predict.main`, `predict_booking`, `print_result` | valid: "Predicted ADR: 125.07 … 47.0% -> likely to cancel (threshold 0.30)"; test `test_cli_valid_example` | ✅ |
| 42 | App: dataset info, artifacts, comparison, tuning, ADR + cancel prediction, clustering, selected model | `app.RESULT_PAGES`, `show_predict_page`, `show_models_in_use` | AppTest: all 7 pages render, no exception, no missing files | ✅ |
| 43 | App never trains or writes | `app.py` only reads files and calls `predict` | AppTest snapshot: "files changed by the app: []" | ✅ |
| 44 | Bonus 1: validation messages | `predict.validate_input`, `check_numbers`, `check_combinations`, `check_text` | CLI: missing Children → warning; Agent=99999 → warning; Meal=XYZ → "not allowed. Allowed values: BB, FB, HB, SC.", exit 1; LeadTime= → "missing", exit 1; app: Adults=0 and LeadTime=-5 → error, 0 metrics shown; tests `test_validate_input_rejects_unknown_meal`, `test_unseen_agent_is_only_a_warning`, `test_cli_invalid_value` | ✅ |
| 45 | Bonus 2: real-time prediction | `app.booking_inputs` (plain widgets, no form), `get_models` (`st.cache_resource`), `show_prediction` (ms) | AppTest: 0 buttons; LeadTime 60 → 300 changed ADR 125.07 → 107.20 and cancel 47.0% → 67.8%; caption "Prediction time: ADR … ms, cancellation … ms. Models loaded once in … ms." | ✅ |
| 46 | Required tests | `tests/test_simple.py` (7 tests) | `pytest`: 7 passed | ✅ |
| 47 | Reproducible from scratch via README | README steps 1-5 | repro test (see top of this section) | ✅ |
| 48 | Small tuning, each step a few minutes | small grids (D16-D17) | `run_all_log.txt`: steps 3/4/5 took 44.6 / 50.9 / 66.4 s; whole run 177.6 s | ✅ |
| 49 | README and requirements.txt | `README.md`, `requirements.txt` | followed in the repro test | ✅ |
| 50 | Report with every section, new numbers only, states rebuild | `REPORT.md` (16 sections, same as the old report) | number-check script; note at the top of REPORT.md | ✅ |
| 51 | Team contributions, roles, commit SHA | REPORT §15 and header, README | written as TODO | TODO |
| 52 | No hard-coded predictions | `predict.predict_booking` calls the loaded pipelines | predictions change with inputs (AppTest) | ✅ |
| 53 | beginner-ml code style | all `.py` files | style-check script: no classes, lambdas, comprehensions, `*args/**kwargs`, unpacking or one-line if/else; a comment above every function; only `@st.cache_resource`; functions ≤ 29 lines (only three `main()` functions are 26-29 lines) | ✅ |
| 54 | STUDY_GUIDE.md and DECISIONS.md | both files | 39 decisions; 30 questions | ✅ |

**Only the team can fill in:** member names, student IDs, GitHub accounts, roles and contributions
(README "Team", REPORT header and §15), and the submitted commit SHA (README and REPORT header).
