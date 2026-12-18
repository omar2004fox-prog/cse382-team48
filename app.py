"""Streamlit web app: live prediction plus pages that show the saved results.

Start it with: streamlit run app.py
The app never trains a model and never writes to outputs/. It only loads the saved
models (made by step3 and step4) and shows the files written by the step scripts.
"""

import datetime
import os
import time

import pandas as pd
import streamlit as st

import helpers
import predict

# Result pages: for each page, the tables (CSV/JSON) and figures (PNG) it shows
RESULT_PAGES = {
    "Data and EDA": (
        ["outputs/data/data_check.csv", "outputs/data/row_counts.csv",
         "outputs/eda/column_overview.csv", "outputs/eda/unusual_values.csv",
         "outputs/eda/leakage_reservation_status.csv"],
        ["outputs/eda/target_distributions.png", "outputs/eda/missing_values.png",
         "outputs/eda/numeric_histograms.png", "outputs/eda/skewed_raw_vs_log.png",
         "outputs/eda/numeric_boxplots.png", "outputs/eda/adr_by_month.png",
         "outputs/eda/cancel_rate_by_category.png", "outputs/eda/spearman_correlation.png"]),
    "Regression (ADR) results": (
        ["outputs/regression/selected_model.json", "outputs/regression/comparison.csv",
         "outputs/regression/tuning_linear_regression.csv",
         "outputs/regression/tuning_random_forest.csv", "outputs/regression/tuning_xgboost.csv"],
        ["outputs/regression/baseline_vs_tuned.png", "outputs/regression/predicted_vs_actual.png"]),
    "Classification (IsCanceled) results": (
        ["outputs/classification/selected_model.json", "outputs/classification/comparison.csv",
         "outputs/classification/oof_confusion_matrices.csv",
         "outputs/classification/threshold_search.csv",
         "outputs/classification/tuning_logistic_regression.csv",
         "outputs/classification/tuning_random_forest.csv",
         "outputs/classification/tuning_xgboost.csv"],
        ["outputs/classification/threshold_search.png", "outputs/classification/oof_roc_pr.png"]),
    "PCA and LDA": (
        ["outputs/pca_lda/chosen_k.json", "outputs/pca_lda/comparison.csv"],
        ["outputs/pca_lda/explained_variance_regression.png",
         "outputs/pca_lda/explained_variance_classification.png"]),
    "Clustering": (
        ["outputs/clustering/comparison.csv", "outputs/clustering/floor_check.csv",
         "outputs/clustering/k2_vs_k3.csv", "outputs/clustering/kmeans_profiles.csv",
         "outputs/clustering/gmm_profiles.csv", "outputs/clustering/agglomerative_profiles.csv",
         "outputs/clustering/search.csv"],
        ["outputs/clustering/kmeans_search.png", "outputs/clustering/gmm_search.png",
         "outputs/clustering/agglomerative_search.png", "outputs/clustering/kmeans_pca2d.png",
         "outputs/clustering/gmm_pca2d.png", "outputs/clustering/agglomerative_pca2d.png",
         "outputs/clustering/agglomerative_dendrogram.png"]),
    "Final test and time check": (
        ["outputs/final/test_regression.csv", "outputs/final/test_classification.csv",
         "outputs/time_check/time_check.csv"],
        ["outputs/final/test_predicted_vs_actual.png", "outputs/final/test_confusion_matrix.png"]),
}


# Load both models ONCE per server. st.cache_resource keeps them in memory, so moving a
# slider does not reload (and never retrains) anything. Also returns the load time.
@st.cache_resource
def get_models():
    start = time.perf_counter()
    regression_model, classification_model = predict.load_models()
    load_ms = (time.perf_counter() - start) * 1000
    return regression_model, classification_model, load_ms


# Show one saved table (CSV or JSON), or a note if the step has not been run yet
def show_table(relative_path):
    path = helpers.full_path(relative_path)
    st.markdown("**" + relative_path + "**")
    if not os.path.exists(path):
        st.info("Not found yet. Run the step scripts (python run_all.py) first.")
    elif relative_path.endswith(".json"):
        st.json(helpers.load_json(relative_path))
    else:
        st.dataframe(pd.read_csv(path))


# Show one saved figure, or a note if it does not exist yet
def show_image(relative_path):
    path = helpers.full_path(relative_path)
    if os.path.exists(path):
        st.image(path, caption=relative_path)
    else:
        st.info(relative_path + " not found yet. Run python run_all.py first.")


# A result page: all its tables, then all its figures
def show_result_page(name):
    st.header(name)
    tables, images = RESULT_PAGES[name]
    for relative_path in tables:
        show_table(relative_path)
    for relative_path in images:
        show_image(relative_path)


# The input widgets of the Predict page. Returns the booking as a dictionary.
# There is no submit button: every change reruns the script and updates the prediction.
def booking_inputs(allowed):
    left, middle, right = st.columns(3)
    arrival = left.date_input("Arrival date", datetime.date(2017, 7, 10), key="ArrivalDate")
    row = {"ArrivalDateMonth": helpers.MONTHS[arrival.month - 1],
           "ArrivalDateWeekNumber": arrival.isocalendar()[1],
           "ArrivalDateDayOfMonth": arrival.day}
    row["LeadTime"] = left.number_input("Lead time (days)", value=60, step=1, key="LeadTime")
    row["StaysInWeekendNights"] = left.number_input("Weekend nights", value=1, step=1, key="StaysInWeekendNights")
    row["StaysInWeekNights"] = left.number_input("Week nights", value=2, step=1, key="StaysInWeekNights")
    row["Adults"] = middle.number_input("Adults", value=2, step=1, key="Adults")
    row["Children"] = middle.number_input("Children", value=0, step=1, key="Children")
    row["Babies"] = middle.number_input("Babies", value=0, step=1, key="Babies")
    row["IsRepeatedGuest"] = middle.selectbox("Repeated guest (1 = yes)", [0, 1], key="IsRepeatedGuest")
    row["PreviousCancellations"] = middle.number_input("Previous cancellations", value=0, step=1, key="PreviousCancellations")
    row["PreviousBookingsNotCanceled"] = middle.number_input("Previous bookings not canceled", value=0, step=1, key="PreviousBookingsNotCanceled")
    row["DaysInWaitingList"] = middle.number_input("Days in waiting list", value=0, step=1, key="DaysInWaitingList")
    for column in ["Meal", "MarketSegment", "DistributionChannel", "ReservedRoomType",
                   "DepositType", "CustomerType"]:
        row[column] = right.selectbox(column, allowed[column], key=column)
    row["Agent"] = right.text_input("Agent ID (empty = no agent)", value="9", key="Agent")
    row["Company"] = right.text_input("Company ID (empty = no company)", value="", key="Company")
    return row


# Set the default choices of the selectboxes to a typical booking
def set_default_choices(allowed):
    defaults = {"Meal": "BB", "MarketSegment": "Online TA", "DistributionChannel": "TA/TO",
                "ReservedRoomType": "A", "DepositType": "No Deposit", "CustomerType": "Transient"}
    for column in defaults:
        if column not in st.session_state and defaults[column] in allowed[column]:
            st.session_state[column] = defaults[column]


# The Predict page: inputs, validation, live prediction and timing
def show_predict_page():
    st.header("Predict one booking (live)")
    if not predict.models_exist():
        st.error(predict.MISSING_MESSAGE)
        return
    allowed = predict.load_allowed_values()
    config = helpers.load_config()
    set_default_choices(allowed)
    row = booking_inputs(allowed)

    # Validate first: on any error show it and make NO prediction
    errors, warnings = predict.validate_input(row)
    for message in warnings:
        st.warning(message)
    if len(errors) > 0:
        for message in errors:
            st.error(message)
        return

    # Predict with the models that were loaded once
    regression_model, classification_model, load_ms = get_models()
    result = predict.predict_booking(row, regression_model, classification_model, config["threshold"])
    show_prediction(result, load_ms)
    show_models_in_use()


# Show the two predictions, the decision with its threshold, and the time in ms
def show_prediction(result, load_ms):
    decision = "likely to stay"
    if result["will_cancel"]:
        decision = "likely to cancel"
    left, right = st.columns(2)
    left.metric("Predicted ADR", f"{result['adr']:.2f} EUR per night")
    right.metric("Cancellation probability", f"{100 * result['probability']:.1f}%")
    st.markdown(f"**Decision:** {decision} (threshold {result['threshold']:.2f}, chosen on training data)")
    st.caption(f"Prediction time: ADR {result['adr_ms']:.1f} ms, cancellation "
               f"{result['cancel_ms']:.1f} ms. Models loaded once in {load_ms:.0f} ms.")


# Show which models are deployed and their CV scores (from the step3/step4 summaries)
def show_models_in_use():
    for task in ["regression", "classification"]:
        path = "outputs/" + task + "/selected_model.json"
        if os.path.exists(helpers.full_path(path)):
            chosen = helpers.load_json(path)
            st.caption(task + " model: " + chosen["model"] + " (" + chosen["config"] + "), rule: " + chosen["rule"])


def main():
    st.set_page_config(page_title="City Hotel bookings", layout="wide")
    st.title("City Hotel (H2) bookings: ADR, cancellation and segments")
    pages = ["Predict"] + list(RESULT_PAGES.keys())
    page = st.sidebar.radio("Page", pages, key="page")
    if page == "Predict":
        show_predict_page()
    else:
        show_result_page(page)


main()
