"""Step 5: clustering with K-Means, Agglomerative and GMM (no outcome columns used).

Reads:  data/train.csv (the test set is NOT used here)
Writes: outputs/clustering/ (search tables, chosen k, floor check, k=2 vs k=3, profiles, figures),
        models/cluster_kmeans.joblib
Run alone with: python step5_clustering.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

import helpers

OUT = "outputs/clustering/"
K_VALUES = [2, 3, 4, 5, 6, 7, 8, 9, 10]
CLUSTER_COLUMNS = helpers.CLUSTER_SKEWED + helpers.CLUSTER_BINARY + helpers.CLUSTER_CATEGORICAL


# Score one clustering result: silhouette (higher = better separated),
# Davies-Bouldin (lower = better) and the share of rows in the smallest cluster
def score_labels(X, labels, config):
    if len(X) > config["silhouette_sample"]:
        silhouette = silhouette_score(X, labels, sample_size=config["silhouette_sample"],
                                      random_state=42)
    else:
        silhouette = silhouette_score(X, labels)
    sizes = np.bincount(labels)
    return {"silhouette": round(float(silhouette), 4),
            "davies_bouldin": round(float(davies_bouldin_score(X, labels)), 4),
            "smallest_cluster_share": round(float(sizes.min() / len(labels)), 4)}


# Make a clustering model from its name and settings
def make_model(algorithm, k, setting):
    if algorithm == "K-Means":
        return KMeans(n_clusters=k, n_init=10, random_state=42)
    if algorithm == "GMM":
        return GaussianMixture(n_components=k, covariance_type=setting, random_state=42)
    return AgglomerativeClustering(n_clusters=k, linkage=setting)


# Try every k (and every covariance type / linkage) and score each result
def search(algorithm, settings, X, config):
    rows = []
    for setting in settings:
        for k in K_VALUES:
            model = make_model(algorithm, k, setting)
            labels = model.fit_predict(X)
            row = {"algorithm": algorithm, "setting": setting, "k": k}
            row.update(score_labels(X, labels, config))
            if algorithm == "GMM":
                row["bic"] = round(float(model.bic(X)), 1)
            rows.append(row)
    return rows


# The rule for choosing k: among settings whose smallest cluster has at least `floor`
# of the rows, take the highest silhouette (a tie goes to the lower Davies-Bouldin).
# Without the floor, a "cluster" of 3 odd bookings would win. Returns None if nothing passes.
def choose_setting(table, floor):
    allowed = table[table["smallest_cluster_share"] >= floor]
    if len(allowed) == 0:
        return None
    return allowed.sort_values(["silhouette", "davies_bouldin"], ascending=[False, True]).iloc[0]


# Sensitivity check: which k does each algorithm pick with a floor of 1%, 2% and 5%?
def floor_check(search_table):
    rows = []
    for algorithm in ["K-Means", "GMM", "Agglomerative"]:
        part = search_table[search_table["algorithm"] == algorithm]
        for floor in [0.01, 0.02, 0.05]:
            best = choose_setting(part, floor)
            if best is None:
                rows.append({"algorithm": algorithm, "floor": floor, "chosen_k": "none passes"})
            else:
                rows.append({"algorithm": algorithm, "floor": floor, "chosen_k": int(best["k"]),
                             "setting": best["setting"], "silhouette": best["silhouette"]})
    return pd.DataFrame(rows)


# Small table comparing the best allowed setting at k = 2 with the best at k = 3
# (same floor rule as the main choice)
def k2_vs_k3(search_table, floor):
    rows = []
    for algorithm in ["K-Means", "GMM", "Agglomerative"]:
        for k in [2, 3]:
            part = search_table[(search_table["algorithm"] == algorithm) & (search_table["k"] == k)]
            best = choose_setting(part, floor)
            if best is None:
                rows.append({"algorithm": algorithm, "k": k, "setting": "none passes the floor"})
                continue
            rows.append({"algorithm": algorithm, "k": k, "setting": best["setting"],
                         "silhouette": best["silhouette"], "davies_bouldin": best["davies_bouldin"],
                         "smallest_cluster_share": best["smallest_cluster_share"]})
    return pd.DataFrame(rows)


# Baselines = default settings. K-Means default is k=8. GMM's default (1 component) is not a
# clustering, so its baseline uses 8 components like K-Means. Agglomerative default: ward, k=2.
def run_baselines(X_full, X_sample, config):
    models = [("K-Means", KMeans(random_state=42), X_full, "default (k=8)"),
              ("GMM", GaussianMixture(n_components=8, random_state=42), X_full, "8 components, full"),
              ("Agglomerative", AgglomerativeClustering(), X_sample, "default (ward, k=2)")]
    rows = []
    for algorithm, model, X, setting in models:
        labels = model.fit_predict(X)
        row = {"algorithm": algorithm, "config": "baseline", "setting": setting,
               "k": len(np.unique(labels)), "rows_used": len(X)}
        row.update(score_labels(X, labels, config))
        rows.append(row)
    return rows


# Cluster profiles: size and average booking characteristics of each cluster
# (original values, not scaled). IsCanceled is NOT used here on purpose.
def profile(data, labels):
    data = data.copy()
    data["cluster"] = labels
    numbers = data.groupby("cluster")[helpers.CLUSTER_SKEWED + helpers.CLUSTER_BINARY].mean().round(2)
    numbers.insert(0, "share", (data["cluster"].value_counts(normalize=True).sort_index()).round(3))
    for column in helpers.CLUSTER_CATEGORICAL:
        most_common = []
        for cluster in numbers.index:
            most_common.append(data[data["cluster"] == cluster][column].mode()[0])
        numbers["most_common_" + column] = most_common
    return numbers


# Figure: silhouette for every k, one line per setting
def plot_search(search_table, algorithm):
    part = search_table[search_table["algorithm"] == algorithm]
    plt.figure(figsize=(6, 4))
    for setting in part["setting"].unique():
        rows = part[part["setting"] == setting]
        plt.plot(rows["k"], rows["silhouette"], marker="o", label=str(setting))
    plt.xlabel("k (number of clusters)")
    plt.ylabel("silhouette")
    plt.title(algorithm + ": silhouette by k")
    plt.legend()
    plt.tight_layout()
    plt.savefig(helpers.full_path(OUT + algorithm.lower().replace("-", "") + "_search.png"), dpi=110)
    plt.close()


# Figure: the clusters drawn on the first two principal components (a 2D picture)
def plot_pca_2d(X, labels, algorithm):
    points = PCA(n_components=2, random_state=42).fit_transform(X)
    plt.figure(figsize=(6, 5))
    plt.scatter(points[:, 0], points[:, 1], c=labels, s=3, cmap="tab10", alpha=0.5)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(algorithm + " clusters on 2 principal components")
    plt.tight_layout()
    plt.savefig(helpers.full_path(OUT + algorithm.lower().replace("-", "") + "_pca2d.png"), dpi=110)
    plt.close()


# Figure: dendrogram of Ward clustering on the 5,000-row sample (last 30 merges shown)
def plot_dendrogram(X_sample):
    merges = linkage(X_sample, method="ward")
    plt.figure(figsize=(10, 4))
    dendrogram(merges, truncate_mode="lastp", p=30)
    plt.title("Dendrogram (Ward, 5,000-row sample)")
    plt.ylabel("merge distance")
    plt.tight_layout()
    plt.savefig(helpers.full_path(OUT + "agglomerative_dendrogram.png"), dpi=110)
    plt.close()


# Fit the chosen setting of each algorithm, save its profile and 2D figure, and return a row
def fit_optimized(algorithm, best, X, data, config):
    model = make_model(algorithm, int(best["k"]), best["setting"])
    labels = model.fit_predict(X)
    profile(data, labels).to_csv(helpers.full_path(OUT + algorithm.lower().replace("-", "") + "_profiles.csv"))
    plot_pca_2d(X, labels, algorithm)
    row = {"algorithm": algorithm, "config": "optimized",
           "setting": str(best["setting"]) + ", k=" + str(int(best["k"])),
           "k": int(best["k"]), "rows_used": len(X)}
    row.update(score_labels(X, labels, config))
    return row, model


# Training rows only; identical rows on the clustering columns are kept once.
# Returns the original rows, the fitted preprocessing and the prepared numbers, plus a
# random sample of 5,000 rows for Agglomerative (it needs memory for every pair of rows).
def prepare_cluster_data(config):
    train, test = helpers.load_train_test(config)
    data = train[CLUSTER_COLUMNS].drop_duplicates()
    prep = helpers.build_cluster_preprocessor()
    X_full = prep.fit_transform(data)
    sample_rows = np.random.RandomState(42).choice(len(X_full), config["agglomerative_sample"],
                                                   replace=False)
    return data, prep, X_full, data.iloc[sample_rows], X_full[sample_rows]


# Search k for every algorithm and save the search, the floor check and the k=2 vs k=3 table
def search_all(X_full, X_sample, config):
    rows = search("K-Means", ["k-means++"], X_full, config)
    rows = rows + search("GMM", ["full", "diag"], X_full, config)
    rows = rows + search("Agglomerative", ["ward", "average", "complete"], X_sample, config)
    search_table = pd.DataFrame(rows)
    search_table.to_csv(helpers.full_path(OUT + "search.csv"), index=False)
    floor_check(search_table).to_csv(helpers.full_path(OUT + "floor_check.csv"), index=False)
    table = k2_vs_k3(search_table, config["cluster_floor"])
    table.to_csv(helpers.full_path(OUT + "k2_vs_k3.csv"), index=False)
    return search_table


def main():
    config = helpers.load_config()
    helpers.make_folder(OUT)
    data, prep, X_full, data_sample, X_sample = prepare_cluster_data(config)
    search_table = search_all(X_full, X_sample, config)

    # Baseline and optimized result of each algorithm in one comparison table
    comparison = run_baselines(X_full, X_sample, config)
    for algorithm, X, part_data in [("K-Means", X_full, data), ("GMM", X_full, data),
                                    ("Agglomerative", X_sample, data_sample)]:
        part = search_table[search_table["algorithm"] == algorithm]
        best = choose_setting(part, config["cluster_floor"])
        row, model = fit_optimized(algorithm, best, X, part_data, config)
        comparison.append(row)
        plot_search(search_table, algorithm)
        if algorithm == "K-Means":
            joblib.dump(Pipeline([("prep", prep), ("model", model)]),
                        helpers.full_path("models/cluster_kmeans.joblib"))
    pd.DataFrame(comparison).to_csv(helpers.full_path(OUT + "comparison.csv"), index=False)
    plot_dendrogram(X_sample)
    print(pd.DataFrame(comparison).to_string(index=False))
    print("Step 5 done: results in outputs/clustering/")

if __name__ == "__main__":
    main()
