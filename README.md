# CSE382 Project - City Hotel Booking Demand

Machine learning project for CSE382 (Introduction to Machine Learning).
We use the City Hotel dataset (H2.csv) to predict the average daily rate (ADR),
predict whether a booking gets canceled, and find groups of similar bookings.

Repo: https://github.com/omar2004fox-prog/cse382-team49

## Team

| Name | Part |
|---|---|
| Omar Khaled | Data Understanding & EDA |
| Abdallah Tamer | Preprocessing, Features & Leakage |
| Karim Magdy | Regression Baseline |
| Ahmed Ahmed Reda | Classification Baseline |
| Mohanned Ahmed | Clustering Baseline |

## How to run

Make a virtual environment and install the packages:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Mac or Linux use `source .venv/bin/activate` instead of the second line.

Run the data analysis:

```
python main.py analyze
```

This downloads H2.csv into data/raw if it is not there, checks it, and saves the
plots and tables in outputs/eda.

Run the tests:

```
python -m pytest tests -q
```

## Folders

- `src/data` - loading and checking the dataset
- `src/eda` - exploratory analysis
- `src/preprocessing`, `src/features` - preprocessing and feature selection
- `src/regression` - ADR prediction
- `src/classification` - cancellation prediction
- `src/clustering` - clustering
- `reports` - report sections
- `outputs` - generated plots and tables
- `tests` - tests