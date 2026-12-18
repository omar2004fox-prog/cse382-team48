# CSE382 Project: City Hotel bookings

This project uses machine learning (computer programs that learn from examples) on hotel bookings. It predicts the price per night (ADR), predicts whether a booking will be canceled, and finds groups of similar bookings.

- GitHub repository: https://github.com/omar2004fox-prog/cse382-team49
- Submitted commit SHA: 94e5e33deffe1004473726496fa84bd7668d7150
- Data: only `H2.csv` (the City Hotel file) is used. It comes from https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv and is downloaded into `data/raw/` for you.

## Team

| Name | Student ID | GitHub account | Role |
|---|---|---|---|
| Omar Khaled | 23P0176 | `omar2004fox-prog` | Classification, hyperparameter tuning, OOF decision threshold & leakage audit |
| Abdallah Tamer | 23P0092 | `abdallahtamer1-blip` | Data cleaning, feature engineering, preprocessing pipelines, grouped split/CV & PCA/LDA |
| Karim Magdy | 23P0068 | `karimmagdykimo-99` | Exploratory data analysis (EDA) & ADR regression models and tuning |
| Ahmed Ahmed Reda | 23P0151 | `shorbagy22` | Unsupervised clustering (K-Means, GMM, Agglomerative) & time-based robustness check |
| Mohaned Ahmed | 23P0093 | `mohanedtyseer05-glitch` | Project skeleton, final test evaluation, CLI, command runner, Streamlit app & pytest suite |

## What you need

- Python 3.13
- About 1 GB of free space

## Setup (first time only)

1. Open the project folder in VS Code. Then open a terminal: menu **Terminal > New Terminal**.

2. Create the virtual environment (a private box for this project's libraries):

```
python -m venv .venv
```

macOS/Linux:

```
python3 -m venv .venv
```

3. Activate it (switch it on). You will see `(.venv)` at the start of the line:

```
.venv\Scripts\activate
```

macOS/Linux:

```
source .venv/bin/activate
```

4. Install the libraries:

```
pip install -r requirements.txt
```

Next time, only do step 3 (activate) before you run anything.

## Run everything

```
python run_all.py
```

This takes about 3 minutes. It downloads `H2.csv` if it is missing, then creates all results and models.

## Run one step by name (`main.py`)

`main.py` runs any step with a short name. `python main.py` alone shows this list.

| Command | Runs |
|---|---|
| `python main.py prepare` | `step1_prepare_data.py` |
| `python main.py analyze` | `step2_eda.py` |
| `python main.py regression` | `step3_regression.py` |
| `python main.py classification` | `step4_classification.py` |
| `python main.py cluster` | `step5_clustering.py` |
| `python main.py pca-lda` | `step6_pca_lda.py` |
| `python main.py time-check` | `step7_time_check.py` |
| `python main.py evaluate` | `step8_final_test.py` (scores the test set once only) |
| `python main.py all` | `run_all.py` |
| `python main.py predict --set LeadTime=200` | `predict.py` with the same options |
| `python main.py app` | `streamlit run app.py` |

An unknown command prints the list and stops with an error.

## Use the project

**Command line (CLI).** Predict one example booking:

```
python predict.py
```

Change one value with `--set`:

```
python predict.py --set LeadTime=200
```

A wrong value shows an error and no prediction:

```
python predict.py --set Meal=XYZ
```

**App.** Start it, then open http://localhost:8501 in your browser:

```
streamlit run app.py
```

Stop the app with Ctrl+C in the terminal.

**Tests.** Check that everything works:

```
python -m pytest tests -q
```

## What each file does

| File | What it does |
|---|---|
| `step1_prepare_data.py` | Loads, checks and cleans the data, then splits it into train (80%) and test (20%) |
| `step2_eda.py` | Makes tables and charts about the data (EDA, exploring the data) |
| `step3_regression.py` | Trains and tunes 3 models for the price per night, saves the best |
| `step4_classification.py` | Trains and tunes 3 models for cancellation, saves the best, picks the threshold (cut-off probability) |
| `step5_clustering.py` | Finds groups of similar bookings with 3 methods |
| `step6_pca_lda.py` | Tests PCA and LDA (ways to shrink many columns into a few) |
| `step7_time_check.py` | Trains on older bookings and tests on newer ones |
| `step8_final_test.py` | Scores the chosen models on the test set, once |
| `helpers.py` | Shared functions used by all steps |
| `run_all.py` | Runs step 1 to step 8 in order |
| `main.py` | Runs one step by a short name, for example `python main.py regression` |
| `predict.py` | Predicts one booking from the command line and checks the input |
| `app.py` | The web app (Streamlit) |
| `config.yaml` | All settings, such as the random seed and the threshold |

## Where the results are

| Folder | What's inside |
|---|---|
| `outputs/data/` | Row counts and data checks |
| `outputs/eda/` | Data tables and charts |
| `outputs/regression/` | Price model scores and charts |
| `outputs/classification/` | Cancellation model scores, threshold table, charts |
| `outputs/clustering/` | Group scores, group profiles, charts |
| `outputs/pca_lda/` | PCA and LDA results |
| `outputs/time_check/` | Older-vs-newer bookings check |
| `outputs/final/` | Final test set scores |
| `models/` | Saved models (made by `run_all.py`) |

## Common problems

| Problem | Fix |
|---|---|
| "No such file or directory" | The terminal is in the wrong folder. Open the project folder in VS Code and open a new terminal. |
| "streamlit is not recognized" | The virtual environment is off. Activate it (Setup step 3). |
| "Model not found" | Run `python run_all.py` first. |
| VS Code uses the wrong Python | Press Ctrl+Shift+P, choose **Python: Select Interpreter**, pick the one in `.venv`. |
| Windows says running scripts is disabled when you activate | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer Y, then activate again. |

## More information

- [REPORT.md](REPORT.md): the full report with all results.
- [STUDY_GUIDE.md](STUDY_GUIDE.md): every file and function explained, with practice questions.
- [DECISIONS.md](DECISIONS.md): every choice we made and why.
- [REQUIREMENTS_CHECKLIST.md](REQUIREMENTS_CHECKLIST.md): each requirement and where it is met.
