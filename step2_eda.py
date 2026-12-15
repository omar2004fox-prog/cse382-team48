"""Step 2: exploratory data analysis (EDA) of the raw H2 data.

Reads:  data/raw/H2.csv
Writes: tables and figures in outputs/eda/
Run alone with: python step2_eda.py
"""

import matplotlib
matplotlib.use("Agg")   # draw figures to files only (no window pops up)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import helpers

EDA = "outputs/eda/"


# Save the current figure to outputs/eda/ and close it
def save_figure(name):
    plt.tight_layout()
    plt.savefig(helpers.full_path(EDA + name), dpi=110)
    plt.close()


# One row per column: type, missing values, number of different values, min and max
def column_overview(df):
    rows = []
    for column in df.columns:
        values = df[column]
        row = {"column": column, "type": "text",
               "missing": int(values.isna().sum()),
               "missing_percent": round(100 * values.isna().mean(), 2),
               "unique_values": int(values.nunique())}
        if column in helpers.NUMBER_COLUMNS:
            row["type"] = "number"
            row["min"] = values.min()
            row["max"] = values.max()
        rows.append(row)
    return pd.DataFrame(rows)


# Summary statistics of the numeric columns, plus skewness and outlier counts (IQR rule)
def numeric_summary(df):
    table = df[helpers.NUMBER_COLUMNS].describe().T
    table["skew"] = df[helpers.NUMBER_COLUMNS].skew()
    outliers = []
    for column in helpers.NUMBER_COLUMNS:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        limit_low = q1 - 1.5 * (q3 - q1)
        limit_high = q3 + 1.5 * (q3 - q1)
        outliers.append(int(((df[column] < limit_low) | (df[column] > limit_high)).sum()))
    table["iqr_outliers"] = outliers
    return table.round(3)


# Count unusual or impossible values that the cleaning step has to deal with
def unusual_values(df):
    guests = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    rows = [
        ("exact duplicate rows", int(df.duplicated().sum())),
        ("share of exact duplicate rows", round(df.duplicated().mean(), 4)),
        ("cancel rate of duplicate rows", round(df[df.duplicated()]["IsCanceled"].mean(), 4)),
        ("cancel rate of all rows", round(df["IsCanceled"].mean(), 4)),
        ("ADR equal to 0", int((df["ADR"] == 0).sum())),
        ("ADR above 1000", int((df["ADR"] > 1000).sum())),
        ("highest ADR", df["ADR"].max()),
        ("bookings with zero guests", int((guests == 0).sum())),
        ("bookings with zero nights", int((nights == 0).sum())),
    ]
    return pd.DataFrame(rows, columns=["what", "value"])


# Leakage evidence: ReservationStatus tells the answer (Canceled/No-Show = canceled)
def leakage_table(df):
    return pd.crosstab(df["ReservationStatus"], df["IsCanceled"])


# Figure: the two targets (ADR histogram and number of canceled bookings)
def plot_targets(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(df["ADR"].clip(upper=400), bins=60, color="steelblue")
    axes[0].set_title("ADR (EUR per night, cut at 400)")
    counts = df["IsCanceled"].value_counts().sort_index()
    axes[1].bar(["not canceled (0)", "canceled (1)"], counts.values, color=["seagreen", "indianred"])
    axes[1].set_title("IsCanceled")
    save_figure("target_distributions.png")


# Figure: share of missing values per column (only columns that have some)
def plot_missing(overview):
    missing = overview[overview["missing"] > 0]
    plt.figure(figsize=(6, 3))
    plt.barh(missing["column"], missing["missing_percent"], color="gray")
    plt.xlabel("% missing")
    plt.title("Missing values")
    save_figure("missing_values.png")


# Figure: histograms of the main numeric columns (shows skew)
def plot_histograms(df):
    columns = ["LeadTime", "StaysInWeekNights", "StaysInWeekendNights", "Adults",
               "PreviousCancellations", "DaysInWaitingList", "ADR", "TotalOfSpecialRequests"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for i in range(len(columns)):
        ax = axes[i // 4][i % 4]
        ax.hist(df[columns[i]].dropna(), bins=40, color="steelblue")
        ax.set_title(columns[i])
    save_figure("numeric_histograms.png")


# Figure: raw versus log1p(LeadTime) to show why a log helps for skewed counts
def plot_skew(df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(df["LeadTime"], bins=50, color="steelblue")
    axes[0].set_title("LeadTime (raw)")
    axes[1].hist(np.log1p(df["LeadTime"]), bins=50, color="darkorange")
    axes[1].set_title("log1p(LeadTime)")
    save_figure("skewed_raw_vs_log.png")


# Figure: boxplots of numeric columns to show outliers
def plot_boxplots(df):
    columns = ["LeadTime", "ADR", "StaysInWeekNights", "DaysInWaitingList"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for i in range(len(columns)):
        axes[i].boxplot(df[columns[i]].dropna())
        axes[i].set_title(columns[i])
    save_figure("numeric_boxplots.png")


# Figure: mean ADR per arrival month (seasonality)
def plot_adr_by_month(df):
    means = df.groupby("ArrivalDateMonth")["ADR"].mean().reindex(helpers.MONTHS)
    plt.figure(figsize=(9, 4))
    plt.plot(range(12), means.values, marker="o")
    short_names = []
    for month in helpers.MONTHS:
        short_names.append(month[:3])   # "January" -> "Jan"
    plt.xticks(range(12), short_names)
    plt.ylabel("mean ADR (EUR)")
    plt.title("ADR by arrival month")
    save_figure("adr_by_month.png")


# Figure: cancellation rate by deposit type and by market segment (also saved as a table)
def plot_cancel_rates(df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    columns = ["DepositType", "MarketSegment"]
    tables = []
    for i in range(2):
        rates = df.groupby(columns[i])["IsCanceled"].mean().sort_values()
        axes[i].barh(rates.index, rates.values, color="indianred")
        axes[i].set_title("Cancellation rate by " + columns[i])
        table = pd.DataFrame({"column": columns[i], "value": rates.index,
                              "cancel_rate": rates.values.round(4)})
        tables.append(table)
    save_figure("cancel_rate_by_category.png")
    pd.concat(tables).to_csv(helpers.full_path(EDA + "cancel_rate_by_category.csv"), index=False)


# Figure: Spearman correlation between numeric columns (a heatmap drawn with imshow)
def plot_correlation(df):
    corr = df[helpers.NUMBER_COLUMNS].corr(method="spearman")
    plt.figure(figsize=(10, 8))
    plt.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar()
    plt.xticks(range(len(corr)), corr.columns, rotation=90)
    plt.yticks(range(len(corr)), corr.columns)
    plt.title("Spearman correlation")
    save_figure("spearman_correlation.png")
    return corr.round(3)


def main():
    config = helpers.load_config()
    helpers.make_folder(EDA)
    df = helpers.load_raw_data(config)

    # Tables
    overview = column_overview(df)
    overview.to_csv(helpers.full_path(EDA + "column_overview.csv"), index=False)
    numeric_summary(df).to_csv(helpers.full_path(EDA + "numeric_summary.csv"))
    unusual_values(df).to_csv(helpers.full_path(EDA + "unusual_values.csv"), index=False)
    leakage_table(df).to_csv(helpers.full_path(EDA + "leakage_reservation_status.csv"))

    # Figures
    plot_targets(df)
    plot_missing(overview)
    plot_histograms(df)
    plot_skew(df)
    plot_boxplots(df)
    plot_adr_by_month(df)
    plot_cancel_rates(df)
    corr = plot_correlation(df)
    corr.to_csv(helpers.full_path(EDA + "spearman_correlation.csv"))
    print("Step 2 done: EDA tables and figures in outputs/eda/")


if __name__ == "__main__":
    main()
