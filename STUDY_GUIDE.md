# Study guide (for the oral discussion)

This guide explains every file in `new_version/`, every function, and every Python or machine
learning idea used, in simple words. Read it from top to bottom once, then use the 30 questions
at the end to practise.

**The big picture in one paragraph.** We have 79,330 hotel bookings. Step 1 cleans them and puts
20% aside as a **test set** that nobody looks at until the very end. Steps 3 and 4 try three models
each (for the price ADR and for cancellation), compare them fairly with **cross-validation** on the
training data, tune them, and save the best one. Step 5 groups bookings into segments without any
answer column (clustering). Step 6 tries PCA and LDA. Step 7 checks how the models do on later
bookings. Step 8 scores the two chosen models on the test set once. `predict.py` and `app.py` load
the saved models and predict new bookings.

```
H2.csv -> step1 (clean, split) -> train.csv / test.csv
train.csv -> step3 (ADR models)  -> models/regression_model.joblib
          -> step4 (cancel models + threshold) -> models/classification_model.joblib, config.yaml
          -> step5 (clustering), step6 (PCA/LDA), step7 (time check)
test.csv  -> step8 (score once)
models/   -> predict.py (command line), app.py (web app)
```

---

## Part 1. The files and their functions

### config.yaml

All settings in one place: the seed (`random_state: 42`), where the data is, the test size (0.2),
the number of CV folds (3), the cancellation threshold (written by step 4), the clustering floor
(0.02) and the sample sizes. Changing a setting means changing this file, not the code.

### helpers.py

Small functions that several scripts share: reading the settings, loading and cleaning the data,
adding features, and building the preprocessing and cross-validation parts. It also holds the lists
of input columns, so every script uses exactly the same columns.

| Function | Goes in | Comes out | Why it is needed |
|---|---|---|---|
| `full_path(relative_path)` | a path like `"data/train.csv"` | the full path on disk | scripts work no matter which folder you start them from |
| `load_config()` | nothing | a dictionary of all settings | one place for every setting |
| `make_folder(relative_path)` | a folder path | nothing (creates the folder) | output folders must exist before saving |
| `save_json(data, path)` / `load_json(path)` | a dictionary / a path | a file / a dictionary | small results (chosen model, k) are stored as JSON |
| `download_data_if_missing(config)` | the settings | nothing (downloads H2.csv if needed) | a fresh copy can run without the data file |
| `load_raw_data(config)` | the settings | a table (DataFrame) of 79,330 rows | removes padding spaces, turns "NULL" into missing, turns number columns into numbers |
| `add_features(df)` | a table | the table with 6 new columns | TotalNights, TotalGuests, HasAgent, HasCompany, IsFamily, IsWeekendOnly |
| `clean_data(df)` | the raw table | the cleaned table and a list of row counts | removes duplicates and impossible bookings |
| `make_group_ids(df)` | a table | one group number per row | identical-input rows get the same number, so they stay together |
| `regression_rows(df)` | a table | only rows with a valid price | free rooms and the 5,400 typo are not real prices |
| `load_train_test(config)` | the settings | the train and test tables | every step reads the same split |
| `build_preprocessor()` | nothing | a `ColumnTransformer` | fills missing values, scales numbers, one-hot encodes text |
| `build_cluster_preprocessor()` | nothing | a `ColumnTransformer` | the same idea for clustering, plus log1p for long tails |
| `get_features(df)` | a table | only the 26 input columns, text columns as text | the models always get the same columns in the same form |
| `make_cv(config)` | the settings | a `GroupKFold` with 3 folds | the same grouped folds for every model |
| `make_pipeline(model)` | a model | `Pipeline(prep -> model)` | preprocessing is always learned inside the pipeline |
| `fix_sign(scorer_name, value)` | a scorer name and a score | the score with the normal sign | scikit-learn stores errors as negative numbers |
| `cross_validate_baseline(...)` | a pipeline, data, groups, scorers | a row of mean and std scores | scores one model with default settings |
| `grid_search(...)` | a pipeline, a grid, data, groups, scorers | the fitted search and a row of scores | tries every combination and keeps the best |

### step1_prepare_data.py

Loads H2.csv, checks that it really is H2 (79,330 rows, 31 columns, years 2015-2017), cleans it,
removes duplicates and makes **one grouped 80/20 train/test split**. It also saves which values each
text column can take (from the training data), for the input checks of the CLI and app.

| Function | Goes in | Comes out | Why |
|---|---|---|---|
| `check_raw_data(df)` | raw table | a table of checks (found / expected / passed) | proves we use the right file |
| `grouped_split(df, config)` | cleaned table with groups | train table, test table | groups never end up on both sides |
| `make_row_count_table(...)` | row counts, tables | a table for the report | shows how many rows each step removed |
| `save_allowed_values(train, config)` | train table | `models/allowed_values.json` | the CLI/app reject values the model never saw |
| `main()` | nothing | files in `data/`, `models/`, `outputs/data/` | runs the step |

### step2_eda.py

Exploratory data analysis of the raw file: tables (column overview, statistics, unusual values,
leakage evidence, correlation, cancel rates) and 8 figures in `outputs/eda/`.

| Function | What it makes | Why |
|---|---|---|
| `save_figure(name)` | saves and closes the current figure | avoids repeating the same 3 lines |
| `column_overview(df)` | type, missing, unique values, min, max per column | the brief asks for types, missing values, cardinality, ranges |
| `numeric_summary(df)` | mean, std, quartiles, skew, outlier count | skewed variables and outliers |
| `unusual_values(df)` | duplicates, ADR = 0, ADR > 1000, zero guests, zero nights | shows why cleaning is needed |
| `leakage_table(df)` | ReservationStatus vs IsCanceled | proves ReservationStatus is the answer itself |
| `plot_targets`, `plot_missing`, `plot_histograms`, `plot_skew`, `plot_boxplots`, `plot_adr_by_month`, `plot_cancel_rates`, `plot_correlation` | one figure each | the EDA plots |

### step3_regression.py

Predicts ADR. Compares Linear Regression, Random Forest and XGBoost, each with default settings
(baseline) and tuned with a small grid, using 3-fold grouped CV on the training rows. Saves the
model with the lowest CV RMSE as `models/regression_model.joblib`.

| Function | Goes in | Comes out | Why |
|---|---|---|---|
| `baseline_models()` | nothing | dictionary name → default model | the untuned versions |
| `tuning_grids()` | nothing | dictionary name → (model, grid) | what values tuning tries |
| `run_baselines(X, y, groups, config)` | training data | list of score rows | scores the reference and the 3 baselines |
| `run_tuning(X, y, groups, config)` | training data | score rows and the fitted searches | tunes the 3 models; saves every candidate |
| `choose_and_fit(table, searches, X, y)` | comparison table | best row, fitted pipeline | applies the selection rule (lowest RMSE) |
| `plot_baseline_vs_tuned(table)` | comparison table | bar chart | shows what tuning gained |
| `plot_predicted_vs_actual(...)` | chosen pipeline, data | scatter plot | out-of-fold predictions vs real ADR |
| `save_summary(best, train_rows)` | best row | `selected_model.json` | later steps and the app read the choice |

### step4_classification.py

Predicts IsCanceled. Same structure as step 3 with Logistic Regression, Random Forest and XGBoost,
chosen by the highest CV PR-AUC. Then chooses the **decision threshold** on out-of-fold
probabilities of the training data and writes it into `config.yaml`. The inputs do not include ADR.

| Function | Goes in | Comes out | Why |
|---|---|---|---|
| `baseline_models()`, `tuning_grids()`, `run_baselines`, `run_tuning`, `choose_and_fit` | as in step 3 | as in step 3 | same idea; metric PR-AUC |
| `threshold_table(y, probabilities)` | true answers, probabilities | table of precision/recall/F1 for 0.10…0.90 | to find the best threshold |
| `write_threshold_to_config(threshold)` | a number | updated `config.yaml` | the CLI and app read it from there |
| `save_confusion_matrices(...)` | answers, probabilities, threshold | table of TN/FP/FN/TP at 0.5 and at the threshold | shows the effect of the threshold |
| `plot_threshold`, `plot_roc_pr` | tables / probabilities | figures | threshold curve, ROC and PR curves |
| `choose_threshold(...)` | chosen pipeline, data | best row of the threshold table, probabilities | out-of-fold probabilities → best F1 |
| `save_summary(...)` | best model and threshold rows | `selected_model.json` | later steps read it |

### step5_clustering.py

Groups bookings without any answer column, using K-Means, GMM and Agglomerative clustering. Tries
k = 2…10, scores every result, chooses k with the "smallest cluster ≥ 2%" rule, checks the rule with
1%, 2%, 5%, compares k = 2 with k = 3, and describes the clusters.

| Function | Goes in | Comes out | Why |
|---|---|---|---|
| `score_labels(X, labels, config)` | data, cluster numbers | silhouette, Davies-Bouldin, smallest cluster share | the unsupervised scores |
| `make_model(algorithm, k, setting)` | name, k, setting | a clustering model | one place to create models |
| `search(algorithm, settings, X, config)` | name, settings, data | one score row per (setting, k) | tries every k |
| `choose_setting(table, floor)` | search rows, floor | the best allowed row (or None) | the rule for k |
| `floor_check(search_table)` | all search rows | table of chosen k for 1%, 2%, 5% | sensitivity check |
| `k2_vs_k3(search_table, floor)` | all search rows | small comparison table | owner's rule 4 |
| `run_baselines(X_full, X_sample, config)` | data | score rows for the default settings | the "untuned" versions |
| `profile(data, labels)` | original rows, cluster numbers | average values per cluster | to describe and name the clusters |
| `plot_search`, `plot_pca_2d`, `plot_dendrogram` | results | figures | silhouette curves, 2D picture, dendrogram |
| `fit_optimized(...)` | chosen setting, data | score row and fitted model | fits the chosen setting, saves profile and plot |
| `prepare_cluster_data(config)` | settings | rows, fitted preprocessing, prepared data, 5,000-row sample | training rows only |
| `search_all(X_full, X_sample, config)` | prepared data | the full search table | runs and saves every search |

### step6_pca_lda.py

Measures how much variance each principal component explains, picks k for 95%, and compares models
with and without PCA (and with LDA for classification), all with the same grouped CV.

| Function | Goes in | Comes out | Why |
|---|---|---|---|
| `explained_variance(X, target)` | input table, 0.95 | variance table, k, number of columns | how many components to keep |
| `plot_variance(table, k, task)` | variance table | figure | cumulative explained variance |
| `build(model, reduction)` | model, PCA/LDA or None | a pipeline | prep → (PCA/LDA) → model |
| `compare(combinations, ...)` | list of pipelines | score rows | same CV for every combination |
| `choose_components(train, reg, config)` | data | `chosen_k.json` content | k for both tasks |
| `regression_combinations(k)`, `classification_combinations(k)` | k | lists of (model, features, pipeline) | what to compare |
| `save_reduction_pipelines(train, k)` | data, k | two saved pipelines | the brief asks to save PCA/LDA objects |

### step7_time_check.py

Uses only the training rows. Sorts them by booking date, trains a fresh copy of each chosen model on
the earliest 80% and scores it on the latest 20%, then compares with the CV scores.

| Function | Goes in | Comes out | Why |
|---|---|---|---|
| `booking_dates(df)` | table | booking date per row | arrival date minus lead time |
| `split_by_time(df)` | table | early part, late part | groups take their earliest date, so a group is never split |
| `describe(part)` | a part | rows and date range | for the report |
| `count_moved_rows(early, late)` | both parts | a number | rows that sit early only because of their group |
| `check_regression`, `check_classification` | train, settings | one result row each | the actual check |

### step8_final_test.py

Loads the two chosen models and scores them on the test set once. Refuses to run if the results
already exist, so the test set is not looked at again and again.

| Function | Goes in | Comes out | Why |
|---|---|---|---|
| `test_regression(test, config)` | test table | MAE, MSE, RMSE, R² table | final ADR result |
| `test_classification(test, config)` | test table | scores at the threshold and at 0.5, confusion matrix | final cancellation result |
| `plot_regression`, `plot_confusion` | results | figures | test plots |

### run_all.py

Runs steps 1 to 8 in order and prints how long each took. `STEPS` is a list of (name, module) pairs;
the for-loop calls each module's `main()`.

### main.py (run a step by name)

One entry point for the whole project: `python main.py regression` runs `step3_regression.py`.
`COMMANDS` is a dictionary from command name to script name. It does not change any step file.

| Function | Goes in | Comes out | Why |
|---|---|---|---|
| `print_commands()` | nothing | printed list | shown for no command or an unknown command (exit code 1) |
| `build_command(name, extra_options)` | command name, extra options | list such as `[python, "step3_regression.py"]` | `app` becomes `python -m streamlit run app.py`; `predict` keeps options like `--set Meal=BB` |
| `main()` | `sys.argv` | runs the script, exits with its exit code | so an error in `predict.py` is also an error of `main.py` |

Two ideas: `subprocess.run` starts another program and waits for it; `sys.executable` is the path of
the Python that is running now (the one in `.venv`), so the step uses the same libraries.

### predict.py (the CLI)

Reads one booking (a JSON file, plus optional `--set Column=Value` changes), validates it, loads the
saved models and prints the ADR, the cancellation probability, the decision with the threshold, and
the time in milliseconds. The app imports its functions, so the CLI and the app use the same rules.

| Function | Goes in | Comes out | Why |
|---|---|---|---|
| `is_missing(value)` | any value | True/False | None, "" and NaN all mean "not given" |
| `load_allowed_values()` | nothing | dictionary column → allowed values | from the training data (step 1) |
| `check_number(column, value)` | one value | error text or None | number? whole? not negative? in range? |
| `check_numbers(row)` | booking | errors, warnings | checks every number input |
| `check_combinations(row)` | booking | errors | at least one adult or child, at least one night |
| `check_text(row, allowed)` | booking, allowed values | errors, warnings | fixed columns → error, open columns → warning |
| `validate_input(row)` | booking (dictionary) | (errors, warnings) | the main check; any error = no prediction |
| `make_input_table(row)` | valid booking | one-row table with features | the form the pipelines expect |
| `models_exist()` | nothing | True/False | clear message if step 3/4 were not run |
| `load_models()` | nothing | the two pipelines | loads, never trains |
| `predict_booking(row, ...)` | booking, models, threshold | dictionary with ADR, probability, decision, times | the prediction itself |
| `read_booking(arguments)` | command-line arguments | booking dictionary | JSON file + `--set` changes |
| `print_result(result)` | prediction | printed text | output in plain words |

### app.py (the Streamlit web app)

A page to predict one booking live, and pages that show the saved results of every step. It never
trains and never writes files.

| Function | What it does | Why |
|---|---|---|
| `get_models()` (with `@st.cache_resource`) | loads both models once and measures the load time | moving a slider must not reload or retrain |
| `show_table(path)`, `show_image(path)` | show a saved CSV/JSON or PNG, or a note if missing | result pages |
| `show_result_page(name)` | shows all tables and figures of a page | uses the `RESULT_PAGES` dictionary |
| `booking_inputs(allowed)` | draws the input widgets, returns the booking dictionary | the date picker gives month, week and day |
| `set_default_choices(allowed)` | sets typical default choices | a sensible booking on first load |
| `show_predict_page()` | validate → predict → show | the live prediction page |
| `show_prediction(result, load_ms)` | shows ADR, probability, decision, times | output |
| `show_models_in_use()` | shows the chosen models and the rule | "display the selected model" |

### tests/test_simple.py

Seven short tests: unknown Meal is rejected; unseen Agent is only a warning; the classifier has no
ADR input; the threshold comes from config.yaml; the CLI works for the example; the CLI stops on a
wrong value; the app's Predict page runs with no button and shows the time in ms.

---

## Part 2. Python ideas used (with tiny examples)

**Variable.** A name for a value. `threshold = 0.3`.

**List.** An ordered collection in square brackets. `months = ["January", "February"]`;
`months[0]` is `"January"` (counting starts at 0). `rows.append(row)` adds to the end.

**Dictionary.** Pairs of key → value in curly brackets. `config = {"random_state": 42}`;
`config["random_state"]` gives `42`. `row.update(other)` copies all pairs of `other` into `row`.

**For-loop.** Repeat for every item. `for column in ["Meal", "Agent"]: print(column)`.
`for i in range(10, 91):` gives i = 10, 11, …, 90 (the end is not included).

**If-statement.** Do something only when a condition is true.
`if number < 0: return "cannot be negative"`.

**Function.** A named block of code with inputs and an output.
`def add(a, b): return a + b` → `add(2, 3)` is `5`. We write one comment above each function.

**Returning two values.** `return train, test` sends back a pair; `train, test = grouped_split(...)`
receives both. A name we do not need is called `unused`.

**try / except.** Try something that may fail, and handle the failure.
`try: number = float("abc")` fails, so `except ValueError: return "must be a number"` runs.

**f-string.** Text with values inside: `f"ADR: {adr:.2f}"` with `adr = 125.0712` gives
`"ADR: 125.07"` (`.2f` = 2 decimals).

**`import`.** Use code from another file or library. `import helpers` lets us call
`helpers.load_config()`.

**`if __name__ == "__main__": main()`.** Runs `main()` only when you start the file directly
(`python step3_regression.py`), not when another file imports it (like `run_all.py` does).

**pandas DataFrame.** A table. `df["ADR"]` is one column; `df[df["ADR"] > 0]` keeps rows where ADR
is above 0; `df.groupby("cluster").mean()` gives the average per cluster; `df.to_csv(path)` saves it.

**NumPy.** Fast maths on arrays. `np.cumsum([0.5, 0.3, 0.2])` is `[0.5, 0.8, 1.0]`.

**joblib.** Saves a Python object (our fitted pipeline) to a file and loads it back:
`joblib.dump(model, "m.joblib")`, `model = joblib.load("m.joblib")`.

**YAML / JSON.** Text formats for settings and small results. `yaml.safe_load` turns config.yaml
into a dictionary.

**argparse.** Reads command-line options: `--input file.json`, `--set LeadTime=30`.

**`sys.exit(message)`.** Stops the program; with a text it prints the text and returns exit code 1
(an error), which tests and scripts can check.

**Decorator `@st.cache_resource`.** A line above a function that changes how it runs: Streamlit runs
`get_models()` once and keeps the result in memory for all later reruns.

---

## Part 3. Machine learning ideas used (with tiny examples)

**Features and target.** Features (X) are the inputs (lead time, nights, …); the target (y) is what
we predict (ADR or IsCanceled).

**Regression vs classification.** Regression predicts a number (ADR = 120.5 EUR). Classification
predicts a class (canceled or not), usually through a probability (0.47 → 47%).

**Train/test split.** We put 20% of the rows aside (test) and learn only from the other 80% (train).
The test score then shows how the model does on bookings it never saw.

**Grouped split.** If two rows have identical inputs, they must be on the same side. Otherwise the
model "remembers" a training row and gets its copy in the test set right, which makes the score look
better than it is. Example: row A (train) and its copy A' (test) → the test is too easy.

**Cross-validation (CV).** Split the training rows into 3 folds. Train on folds 1+2, score on fold 3;
train on 1+3, score on 2; train on 2+3, score on 1. Average the 3 scores. Every model is compared on
the same folds, so the comparison is fair, and the test set is not needed to choose.

**GroupKFold.** Cross-validation where a group is never split between folds (same reason as above).

**Out-of-fold predictions (`cross_val_predict`).** Each training row gets a prediction from the model
of the fold where that row was *not* used for training. They behave like predictions on new data,
so we can choose the threshold with them without touching the test set.

**Data leakage.** When the model gets information it would not have at prediction time.
Direct example: `ReservationStatus = Canceled` is the answer itself. Indirect example: the number of
special requests grows after booking, and guests who cancel early have less time to add requests, so
the column secretly tells the answer. Leakage makes scores look great in testing and fail in real
use. We avoid it by (1) using only columns known at booking, (2) learning all preprocessing inside
the pipeline on training data, (3) a grouped split, (4) never choosing anything with the test set.

**Pipeline.** A chain of steps that acts like one model: `Pipeline([("prep", ...), ("model", ...)])`.
`fit` learns every step on the training data; `predict` applies all steps to new data. Because the
preprocessing is inside, it is re-learned in each CV fold and saved together with the model.

**ColumnTransformer.** Applies different steps to different columns: numbers get median + scaling,
text gets "None" + one-hot encoding.

**Imputation.** Filling missing values. Children missing → median of the training rows (0).
Agent missing → "None", which means "no agent".

**Scaling (StandardScaler).** Turns each number column into mean 0 and standard deviation 1, so a
column with big numbers (LeadTime up to 629) does not outweigh a small one (Adults up to 4). Needed by
linear models, distances (clustering) and PCA; trees do not need it but it does not hurt them.

**One-hot encoding.** Text → 0/1 columns. Meal = "BB" becomes Meal_BB = 1, Meal_HB = 0, Meal_FB = 0,
Meal_SC = 0. Rare values (< 1% of rows) share one "infrequent" column; an unseen value goes there too.

**log1p.** `log(1 + x)`: shrinks long tails (LeadTime 0…629 becomes 0…6.4) so a few huge values do not
dominate a distance. The "+1" makes it work for 0.

**Linear Regression / Ridge.** Predicts ADR as a weighted sum of the inputs. Ridge adds a penalty
(alpha) that keeps the weights small, to avoid overfitting.

**Logistic Regression.** A linear model for classes: a weighted sum turned into a probability between
0 and 1. `C` controls the penalty (small C = strong penalty). `class_weight="balanced"` gives the
smaller class (canceled) more weight.

**Decision tree, Random Forest.** A tree asks yes/no questions ("LeadTime > 100?"). A Random Forest
averages many trees, each trained on a random sample of rows and columns: an **ensemble**.

**XGBoost (gradient boosting).** Builds trees one after another; each new tree fixes the errors of
the previous ones. `learning_rate` = how big each correction is, `n_estimators` = number of trees,
`max_depth` = how many questions per tree.

**Baseline vs tuned.** Baseline = default settings. Tuned = the best settings found by grid search.

**Hyperparameter tuning (GridSearchCV).** Tries every combination of a small list of settings with
CV and keeps the best. Example: C ∈ {0.01, 0.1, 1, 10} × class_weight ∈ {None, balanced} = 8 tries.

**Regression metrics.** MAE = average absolute error (10 EUR off on average). MSE = average squared
error. RMSE = square root of MSE (in EUR; punishes big errors more). R² = share of the variation
explained (1 is perfect, 0 is as good as always predicting the mean).

**Confusion matrix.** Counts of TN (said "stay", stayed), FP (said "cancel", stayed), FN (said "stay",
canceled), TP (said "cancel", canceled).

**Accuracy, precision, recall, F1.** Accuracy = share of correct answers. Precision = of the bookings
we flagged, how many really canceled: TP / (TP + FP). Recall = of the real cancellations, how many we
found: TP / (TP + FN). F1 = their harmonic mean, 2·P·R / (P + R): high only if both are high.
Example: P = 0.5, R = 0.78 → F1 = 0.61.

**ROC-AUC and PR-AUC.** Both measure how well the probabilities *rank* canceled bookings above the
others, over all thresholds. ROC-AUC 0.5 = random, 1 = perfect. PR-AUC (average precision) focuses on
the canceled class; with only 31% canceled it is the more honest choice. A random model scores about
0.31 PR-AUC here (the reference row).

**Threshold.** The probability above which we say "will cancel". 0.5 is not always best: at 0.3 we
find many more cancellations (recall 0.78) at the cost of more false alarms.

**Clustering.** Grouping rows by similarity, with no answer column. **K-Means**: picks k centres and
assigns each booking to the nearest; moves the centres; repeats. **GMM** (Gaussian Mixture Model):
like K-Means but each cluster is a soft "cloud" with its own shape. **Agglomerative**: starts with
every row as its own cluster and repeatedly merges the two closest (Ward linkage merges the pair that
increases the spread the least).

**Silhouette score.** For each row: how close it is to its own cluster compared with the nearest
other cluster. From -1 to 1; higher = better separated.

**Davies-Bouldin index.** Average similarity between each cluster and its most similar neighbour.
Lower = better.

**Choosing k with a floor.** Highest silhouette, but only among results whose smallest cluster has at
least 2% of rows. Without this, a "cluster" of 3 strange bookings can give a very high silhouette.

**Dendrogram.** A tree picture of the agglomerative merges; the height of a merge shows how different
the two merged groups were.

**PCA (principal component analysis).** Finds new axes (components) that keep as much of the spread
(variance) of the data as possible, ordered from most to least. Keeping 24 of 67 components keeps 95%
of the variance. It ignores the target, so it can drop information that matters for prediction.

**LDA (linear discriminant analysis).** Finds the direction that best *separates the classes*, using
the labels. With 2 classes it gives 1 component. Because it uses labels, it must be fitted on training
folds only (inside the pipeline).

**Overfitting.** A model that learned the training data too closely and does worse on new data.
CV and the untouched test set detect it; our test scores are close to the CV scores.

**Time-based check.** Train on older bookings, test on newer ones, to see how the model does on the
future. Our scores drop (prices rise over the years), so the random-split scores are optimistic.

---

## Part 4. The decisions (from DECISIONS.md), one line each

- **D1** Built in `new_version/`, old code untouched, backup outside the repo: nothing is lost.
- **D2** Eight step scripts, no classes: easy to follow and run one by one.
- **D3** Paths relative to the project folder: works from any folder.
- **D4** No seaborn: not installed; matplotlib is enough.
- **D5** scipy only for the dendrogram: scikit-learn cannot draw one.
- **D6** Remove exact duplicates, zero-guest rows, and input+target duplicates: copies would leak into the test set.
- **D7** One grouped split for all tasks: both models use the same inputs; 0 groups cross.
- **D8** Split not stratified: cancel rate is still equal (31.37% vs 31.35%).
- **D9** ADR rows filter (0 < ADR ≤ 1000, ≥ 1 night): free rooms and typos are not prices.
- **D10** GroupKFold, 3 folds, for both tasks: simple, groups never cross folds, identical folds everywhere.
- **D11** The leakage-audited "time of booking" columns from the old project: no outcome columns.
- **D12** No ADR in the classifier: the real ADR is unknown in the app.
- **D13** EDA on the raw file: it only describes, it chooses nothing.
- **D14** Allowed values saved from training: inputs are checked against what the model saw.
- **D15** Same models and metrics as before: the owner asked for it.
- **D16** GridSearchCV with small grids: easy to explain and fast.
- **D17** The specific grids: a few values around defaults; RF classification depth limited to keep files small.
- **D18** Ridge as tuned Linear Regression: Linear Regression has nothing to tune.
- **D19** Choose by lowest CV RMSE / highest CV PR-AUC: training data only.
- **D20** Reference rows (mean / prior predictor): show what "no model" scores.
- **D21** Threshold from out-of-fold F1 on training data, written to config.yaml: no test set involved.
- **D22** PCA/LDA with default models: simpler; "original" equals the baseline.
- **D23** PCA k for 95% variance: standard, easy to justify.
- **D24** PCA/LDA pipelines saved: the brief asks for it.
- **D25** Clustering on training rows, duplicates once: test untouched, no double counting.
- **D26** Clustering columns with log1p: booking profile, no outcome, no long-tail domination.
- **D27** k rule with a 2% floor, checked at 1%/2%/5% and k = 2 vs 3: avoids tiny "clusters"; shows stability.
- **D28** Baselines = default settings (GMM with 8 components): "untuned" means defaults.
- **D29** Agglomerative on 5,000 rows: memory; the brief allows a documented sample.
- **D30** BIC recorded but not used: it keeps falling with k.
- **D31** K-Means pipeline saved, app only shows clustering: artifact saved, segment prediction not required.
- **D32** Time check by booking date with groups kept together: how the models do on later bookings.
- **D33** Step 8 scores only the chosen models, once: the brief's "do not repeatedly inspect the test set".
- **D34** validate_input errors vs warnings: impossible input stops; new agents only warn.
- **D35** Country not an input: the models do not use it.
- **D36** CLI with a JSON file and `--set`: one simple way to give and change a booking.
- **D37** App date picker; number boxes without a minimum: consistent dates, visible error messages.
- **D38** App only displays results: it never trains or writes.
- **D39** All CPU cores for the forests: a 4th-decimal change in one Random Forest score is possible; nothing depends on it.

---

## Part 5. 30 likely discussion questions with short answers

1. **What is the prediction point, and why does it matter?**
   The time of booking. A column may be an input only if it is known then; otherwise the model would
   use future information (leakage) and fail in real use.

2. **What is data leakage and how did you avoid it?**
   The model seeing information it would not have when predicting. We used only booking-time
   columns, kept all preprocessing inside the pipeline (learned on training folds only), used a
   grouped split, and chose nothing with the test set.

3. **Which columns did you remove because of leakage?**
   ReservationStatus (it is the answer), ReservationStatusDate (set after the outcome),
   AssignedRoomType (check-in), BookingChanges (grows until check-in/cancellation),
   RequiredCarParkingSpaces (arrival), TotalOfSpecialRequests (added after booking), Country
   (often fixed at check-in). ArrivalDateYear is not leakage but cannot generalise to future years.

4. **Why did you remove ADR from the classifier?**
   In the app we only have a *predicted* ADR, not the real one. A model trained on real ADR but
   given a predicted ADR gets different inputs than in training. Without ADR, training and
   prediction use exactly the same columns.

5. **Why a grouped split?**
   Some rows have identical inputs. If one is in train and its copy in test, the model just
   remembers it and the test score is too good. Groups keep identical rows on one side: 0 groups
   cross in our split.

6. **Why did you remove duplicates? What is the risk?**
   25,902 exact duplicates (share 0.3265), with a much higher cancel rate (0.6584 vs 0.4173). Kept,
   they would leak into the test set and distort the class balance. Risk: H2 has no booking ID, so
   some removed rows may be real separate bookings.

7. **Why cross-validation instead of just the test set?**
   To compare and tune many models we need many scores. Using the test set for that would choose
   the model that is lucky on the test set. CV gives reliable scores from training data only.

8. **Why didn't you use the test set to choose the threshold?**
   Choosing anything on the test set makes the test score too optimistic, because the choice is
   fitted to those rows. We chose the threshold on out-of-fold predictions of the training data.

9. **How did you choose the threshold?**
   `cross_val_predict` gave each training row a probability from a model that did not see it. We
   tried 0.10 to 0.90 in steps of 0.01 and took the best F1 for the canceled class: 0.30
   (F1 0.6049 out-of-fold; test F1 0.6089).

10. **What do precision, recall and F1 mean for this hotel?**
    Precision: of the bookings we flag, how many really cancel (0.4985 on the test set at 0.3).
    Recall: of the real cancellations, how many we catch (0.7824). F1 balances the two.

11. **Why PR-AUC to choose the classifier?**
    Only 31% of bookings are canceled. PR-AUC focuses on how well we find that class and does not
    depend on a threshold. A model that predicts nothing useful scores about 0.31.

12. **Which models did you compare and which won?**
    Regression: Linear Regression/Ridge, Random Forest, XGBoost → tuned XGBoost (CV RMSE 16.409).
    Classification: Logistic Regression, Random Forest, XGBoost → tuned XGBoost (CV PR-AUC 0.6289;
    tuned Random Forest 0.6281 is practically tied).

13. **Why do the tree models beat the linear model?**
    ADR depends on combinations (season × room type × segment × group size). Trees can split on
    combinations; a linear model only adds up separate effects.

14. **What does tuning do, and what did it gain?**
    It tries setting combinations with CV and keeps the best. XGBoost ADR: RMSE 17.35 → 16.41.
    Ridge gained nothing (best alpha 0.01, the smallest tried).

15. **What is a Pipeline and why use one?**
    A chain prep → model that acts like one model. Preprocessing is learned inside each CV fold and
    saved with the model, so training, CV and prediction treat data exactly the same way.

16. **How did you handle missing values?**
    Children (4 missing) → training median. Agent and Company missing → "None" = no agent / no
    company (and HasAgent / HasCompany flags). Country was not used.

17. **How did you encode text columns?**
    One-hot encoding. Values in under 1% of training rows share one "infrequent" column, and a value
    never seen in training also goes there, so a new agent does not crash the model.

18. **Why scale the numbers?**
    So that big-number columns do not dominate. Linear and logistic regression, PCA and distance-based
    clustering need it.

19. **Which features did you create and why are they safe?**
    TotalNights, TotalGuests, HasAgent, HasCompany, IsFamily, IsWeekendOnly. Each uses only values
    from the same row that are known at booking, so the same code works for a new booking.

20. **What is PCA and how many components did you keep?**
    PCA builds new axes that keep the most variance. We kept 24 of 67, the smallest number reaching
    95% of the variance.

21. **Why did PCA make the models worse?**
    PCA keeps variance, not predictive power. The dropped 5% contained rare but useful categories
    (like DepositType "Non Refund"), and for XGBoost PCA mixes columns so trees cannot split on one
    meaningful column. Linear RMSE 22.04 → 29.57; XGBoost PR-AUC 0.6235 → 0.5826.

22. **What is LDA and how did it do?**
    LDA finds the one direction that best separates canceled from not canceled, using the labels.
    Logistic Regression lost little (PR-AUC 0.5729 → 0.5665); XGBoost lost more (0.6235 → 0.5566).
    It is fitted inside the pipeline, so only on training folds.

23. **How did you choose k in clustering?**
    Tried k = 2…10. Took the highest silhouette among results whose smallest cluster has at least 2%
    of rows. k = 2 won for all three algorithms, and it stays k = 2 with a 1% or 5% floor (except
    Agglomerative, where nothing passes 5%).

24. **Why the size floor?**
    Without it, average/complete linkage "win" with silhouette 0.79 by cutting off a tiny group
    (0.14% of rows). That is not a segmentation.

25. **How did you keep clustering unsupervised and leakage-free?**
    No outcome columns (no IsCanceled, no ReservationStatus), k chosen by silhouette and
    Davies-Bouldin only, and cancellation is not even shown in the profiles.

26. **What do the clusters mean?**
    K-Means: "planned leisure stays" (70.1%, lead time about 102 days, 3.82 nights, 2.27 guests) and
    "short-notice short trips" (29.9%, about 24 days, 1.94 nights). GMM and Ward isolate a small group
    of returning, mostly corporate guests with previous cancellations and a low ADR.

27. **Why is Agglomerative on a sample?**
    It needs memory for the distance between every pair of rows; for 36,517 rows that is too much.
    The brief allows a documented sample: 5,000 rows, random_state 42.

28. **What does the time-based check show?**
    Trained on the earliest 80% of training bookings and scored on the latest 20%, the ADR RMSE is
    29.6046 (CV 16.409) and the cancellation PR-AUC 0.4789 (CV 0.6289). The random-split scores are
    optimistic for future bookings, mainly because prices rise and the model has no year.

29. **How does the app give real-time predictions without retraining?**
    No form and no button: every widget change reruns the script. The models are loaded once with
    `@st.cache_resource` and only `predict` is called. The page shows the time in ms (a few ms to
    about 30 ms per model).

30. **How do you know the results are reproducible?**
    random_state 42 everywhere, fixed GroupKFold folds, all settings in config.yaml. A fresh copy
    without outputs, models or data was rebuilt by following the README (it even downloaded
    H2.csv itself) and produced the same tables, and the tests passed.
