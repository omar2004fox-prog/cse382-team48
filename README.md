# CSE382 Project - City Hotel Booking Demand

Machine learning project for CSE382 (Introduction to Machine Learning).
We use the City Hotel dataset (H2.csv) to predict the average daily rate (ADR),
predict whether a booking gets canceled, and find groups of similar bookings.

Repo: https://github.com/omar2004fox-prog/cse382-team49

## Team

| Name | GitHub | Part | Status |
|---|---|---|---|
| Omar Khaled | omar2004fox-prog | Data Understanding & EDA | Completed |
| Abdallah Tamer | abdallahtamer1-blip | Preprocessing, Features & Leakage | Completed |
| Karim Magdy | karimmagdykimo-99 | Regression Baseline | Completed |
| Ahmed Ahmed Reda | shorbagy22 | Clustering Baseline | Completed |
| Mohaned Ahmed | mohanedtyseer05-glitch | Classification Baseline | Next |

## How to run

Make a virtual environment and install the packages:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Mac or Linux use `source .venv/bin/activate` instead of the second line.

Run the data analysis (EDA):

```
python main.py analyze
```

This downloads H2.csv into `data/raw` if it is not there, checks it, and saves the
plots and tables in `outputs/eda`.

Run preprocessing, feature engineering, and pipeline fitting:

```
python main.py preprocess --task all
```

This cleans the dataset, derives justified features, isolates an untouched 20% test set (stratified for classification), fits the scikit-learn preprocessing pipelines strictly on training data, and serializes reusable artifacts to `artifacts/`.

Run the clustering baseline (K-Means):

```
python main.py cluster --algorithm kmeans
```

This fits K-Means (k=8) on the train split, tries k = 2..10, and saves the tables
and plots in `outputs/clustering` and the fitted pipeline in `artifacts/`.
Use `--k 5` (for example) to change the number of clusters.

Run the regression baseline (Linear Regression, target ADR):

```
python main.py regress --model linear
```

This cleans the data like the `preprocess` step, runs 5-fold cross-validation on
the train split for a mean predictor and for Linear Regression (untuned), and
saves the tables and plots in `outputs/regression` and the fitted pipeline in
`artifacts/`. The test split is **not** evaluated; add `--eval-test` only for the
final evaluation.

Run the unit test suite:

```
python -m pytest tests -v
```

## Folders

- `src/data` - loading, schema, and train/test splitting (`split.py`)
- `src/eda` - exploratory data analysis
- `src/preprocessing` - data cleaning rules (`cleaning.py`) and scikit-learn transformers (`pipeline.py`)
- `src/features` - derived feature engineering (`engineering.py`) and task-specific feature sets (`feature_sets.py`)
- `src/regression` - ADR prediction baseline
- `src/classification` - cancellation prediction baseline
- `src/clustering` - customer segmentation baseline
- `reports` - report sections:
  - `01_data_understanding_eda.md`
  - `02_preprocessing_features_leakage.md`
  - `03_regression_baseline.md`
  - `05_clustering_baseline.md`
- `outputs` - generated plots and tables
- `artifacts` - serialized preprocessing pipeline artifacts
- `tests` - test suite for cleaning, features, pipelines, and splitting
