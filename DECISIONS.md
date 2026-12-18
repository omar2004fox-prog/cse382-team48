# Decisions

Every choice made while rebuilding the project, with the reason. Rule used each time:
the simplest option that still meets the requirements.

## Structure

| # | Decision | Reason |
|---|---|---|
| D1 | The simpler code was built in `new_version/`; the old code, outputs and report were not changed. A full backup is in `../project-final-backup-before-simplify-2026-12-12/` (outside the repo). | Nothing is lost; the old version can still be compared. |
| D2 | Eight numbered step scripts plus `helpers.py`, no classes, no `src/` package. Each step reads files and writes files. | Easy to follow in order and to run one step alone. |
| D3 | All paths are relative to the `new_version` folder through `helpers.full_path()`. `config.yaml` keeps the file paths that can change (raw data, train, test); the folder names `models/` and `outputs/` are written directly in the code. | Scripts work from any folder; fewer settings to explain. |
| D4 | No seaborn: every figure uses matplotlib (the correlation heatmap uses `plt.imshow`). | seaborn is not installed in the project and the project's rule is "no new libraries". |
| D5 | `scipy` is used only to draw the dendrogram (`scipy.cluster.hierarchy`). | scikit-learn cannot draw a dendrogram; scipy is already installed with scikit-learn and was used by the old project. |

## Data

| # | Decision | Reason |
|---|---|---|
| D6 | Cleaning = remove exact duplicate rows, remove bookings with 0 guests, then remove rows that repeat the model inputs AND both targets (ADR, IsCanceled). | The same rules as the old project; duplicates would otherwise sit in train and test at the same time. The rules are row-by-row, so they are safe before the split. |
| D7 | ONE grouped train/test split (80/20, `GroupShuffleSplit`, random_state 42) for both supervised tasks and clustering. A group = rows with identical model inputs. | Possible because the classifier no longer uses ADR, so both models have exactly the same inputs. One split is simpler than three. Result: 0 groups on both sides (`outputs/data/row_counts.csv`). |
| D8 | The split is not stratified by IsCanceled. | Simpler; the cancellation rate is still the same on both sides (31.37% train, 31.35% test, `row_counts.csv`). |
| D9 | ADR rows: the regression uses only rows with 0 < ADR <= 1000 and at least one night (`helpers.regression_rows`), applied to train in step3 and to test in step8. | Free rooms and the 5,400 typo are not real prices. The filter is row-level and applied the same way on both sides. |
| D10 | Cross-validation: `GroupKFold` with 3 folds for both tasks (no shuffle, so the folds are identical in every step). | Groups never cross folds. The old project used StratifiedGroupKFold for classification; GroupKFold is simpler and the folds are large enough to keep the class balance. |
| D11 | Feature set kept from the old project (18 numeric + 8 text columns; no special requests, Country, parking, booking changes, assigned room, reservation status, year). | These are the leakage-audited "time of booking" columns (old report Section 11). |
| D12 | The classifier does NOT use ADR (owner rule 2). | In the app the real ADR is not known; training and prediction must use the same columns. |
| D13 | EDA uses the raw file (all 79,330 rows). | EDA only describes the data; it chooses nothing for the models. |
| D14 | The allowed values of each text column are saved by step1 from the training data (`models/allowed_values.json`). | The CLI and app check new inputs against values the model has seen. |

## Models and tuning

| # | Decision | Reason |
|---|---|---|
| D15 | Same models and metrics as the old project: Linear Regression / Ridge, Random Forest, XGBoost (regression); Logistic Regression, Random Forest, XGBoost (classification). | Owner asked to keep them. |
| D16 | Tuning uses `GridSearchCV` with small grids (8 combinations, or 5 for Ridge) instead of the old 15-candidate `RandomizedSearchCV`. | A fixed grid is easier to explain and reproduce; each step runs in under a minute (owner rule 8). |
| D17 | Grids: Ridge alpha {0.01, 0.1, 1, 10, 100}. RF regression max_depth {20, None} x min_samples_leaf {2, 5} x max_features {0.3, 0.5}, 200 trees. XGB regression n_estimators {300, 600} x learning_rate {0.05, 0.1} x max_depth {6, 8}. Logistic C {0.01, 0.1, 1, 10} x class_weight {None, balanced}. RF classification max_depth {10, 20} x min_samples_leaf {2, 5} x class_weight {None, balanced}, 200 trees. XGB classification learning_rate {0.05, 0.1} x max_depth {6, 8} x scale_pos_weight {1, 2}, 300 trees. | A few values around the defaults and around the old best settings. RF classification depth is limited so the file stays small (the old unlimited forest was 118-413 MB). |
| D18 | The tuned version of Linear Regression is Ridge. | Linear Regression has no hyperparameters to tune. |
| D19 | Selection rule: lowest mean CV RMSE (regression) and highest mean CV PR-AUC (classification), among all baseline AND tuned configurations. | Same rule as the old project; uses only training data. |
| D20 | A "reference" row (mean predictor / prior predictor) is added to each comparison table. | Shows what "no model" scores, so the numbers have a meaning. The prior predictor never predicts "canceled", which is why scikit-learn prints "Precision is ill-defined" warnings during step4. They are expected. |
| D21 | Threshold: out-of-fold probabilities of the chosen classifier on the training data (`cross_val_predict`, same folds), thresholds 0.10-0.90 step 0.01, best F1 of the canceled class; a tie goes to the lowest threshold. It is written into the `threshold:` line of `config.yaml` by replacing that one line. | Owner rule 3; the line replacement keeps the comments in config.yaml. |
| D22 | PCA/LDA comparisons use the default (baseline) settings of each model. | Simpler than re-using tuned settings, and the "original" row then equals the baseline row of step3/step4, which is an easy check. |
| D23 | PCA keeps the smallest number of components that explains 95% of the variance. | Same rule as the old project; standard and easy to justify. |
| D24 | Fitted PCA and LDA pipelines (with Logistic Regression) are saved in `models/`. | The brief asks to save dimensionality-reduction objects as artifacts. |

## Clustering

| # | Decision | Reason |
|---|---|---|
| D25 | Clustering uses the training rows only, with identical rows on the clustering columns kept once. | The test set stays untouched; duplicates would count the same booking several times. |
| D26 | Clustering columns: LeadTime, TotalNights, TotalGuests, ADR, PreviousCancellations (log1p, then scaled), IsRepeatedGuest (kept 0/1), MarketSegment, CustomerType, Meal (one-hot). | Same as the old project; no outcome columns; log1p stops long tails from dominating distances. |
| D27 | Choice of k: highest silhouette among settings whose smallest cluster has at least 2% of the rows (`cluster_floor` in config.yaml); tie goes to the lower Davies-Bouldin. Also shown for 1%, 2% and 5% (`floor_check.csv`) and k = 2 vs k = 3 (`k2_vs_k3.csv`). | Owner rule 4. Without the floor, average/complete linkage "win" by cutting off a handful of odd bookings. |
| D28 | Baselines: K-Means with all defaults (k = 8, default n_init), GMM with 8 components (its default of 1 component is not a clustering), Agglomerative with defaults (ward, k = 2). | "Untuned" means default settings. K-Means k = 8 in the search uses n_init = 10, which is why its silhouette differs a little from the baseline row. |
| D29 | Agglomerative runs on a random sample of 5,000 training rows (random_state 42); the dendrogram uses the same sample. Silhouette on the full data uses a 10,000-row sample. | Agglomerative needs memory for every pair of rows; the brief allows a documented sample. |
| D30 | GMM BIC is recorded but not used to choose k. | BIC keeps falling as k grows here, so it never picks a small k. |
| D31 | The optimized K-Means pipeline is saved (`models/cluster_kmeans.joblib`), but the app only displays clustering results. | Saves the clustering artifact; a segment for each booking was not required. |

## Checks, CLI and app

| # | Decision | Reason |
|---|---|---|
| D32 | Time check: booking date = arrival date minus LeadTime; every row gets its group's earliest booking date; earliest 80% fit, latest 20% validate; the chosen models' settings are refit with `clone`. | Owner rule 5. Groups stay on one side (3 rows booked late sit on the early side with their group; this is reported). |
| D33 | Step8 scores only the two chosen models, and refuses to run if `outputs/final/` already exists. | Owner asked for "the chosen models, once". All model families are compared with CV in step3/step4. To score again after rebuilding the models, delete `outputs/final/` first. |
| D34 | `validate_input(row)` returns (errors, warnings). Errors: a missing required value, a non-number, a non-whole number, a negative number, week outside 1-53, day outside 1-31, IsRepeatedGuest not 0/1, Adults = 0 with no children, 0 nights, a fixed column value not seen in training. Warnings: missing Children (filled by the model), unseen Agent or Company, a column the model does not use (for example Country). | Owner rule 6. Agent and Company may be empty: that means "no agent" / "no company". |
| D35 | Country is not an input: the models do not use it (leakage audit), so giving it only produces a "not used" warning. | Keeps the CLI and app inputs equal to the model inputs. |
| D36 | The CLI reads `examples/booking_example.json` (or `--input file.json`) and accepts changes with `--set Column=Value`; an empty value means missing. Errors exit with code 1. | One simple way to give a full booking and to test single values. |
| D37 | The app takes the arrival date from a date picker and computes month, week number and day from it. Number boxes have no minimum, so a wrong number reaches `validate_input` and its error message is shown. | Month, week and day can never disagree, and the validation messages are visible in the app. |
| D38 | The app's result pages only display saved CSV/JSON/PNG files; training and tuning are done by the step scripts. | Owner rule 7: the app never trains or writes to outputs/. |
| D39 | Random Forest and XGBoost use all CPU cores (`n_jobs=-1`). The rounded results are identical between runs, except that a Random Forest threshold-based score can change in the 4th decimal (seen once: baseline RF precision 0.5761 vs 0.5762 in the fresh-copy test). | Parallel trees add their probabilities in a slightly different order, so a booking at exactly 0.5 can flip. No choice depends on these scores (PR-AUC and RMSE choose), and one core would make steps 3-4 several times slower. |
| D40 | `main.py` runs each step as a separate program (`subprocess.run` with `sys.executable`) from a plain dictionary of command → script, and passes on the exit code. No command or an unknown command prints the list and exits with code 1. | No step file had to change; the same venv Python is used; `predict` errors still give exit code 1. Exit code 1 without a command because nothing was run. |
