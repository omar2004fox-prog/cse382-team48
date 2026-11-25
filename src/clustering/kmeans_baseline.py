"""K-Means clustering baseline (Milestone 1).

Steps:
  1. clean the data and add the engineered features (same as the other tasks)
  2. keep only the clustering features (no IsCanceled, no outcome columns)
  3. split 80/20 with the team split, fit the preprocessor + K-Means on train only
  4. compute Silhouette and Davies-Bouldin on train and test
  5. try k = 2..10 to see how the scores change with the number of clusters
  6. save tables, plots and the fitted pipeline
"""

import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files without opening a window
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline

from src.data.split import split_data
from src.features.engineering import add_features
from src.features.feature_sets import CLUSTERING_CATEGORICAL, CLUSTERING_NUMERIC
from src.preprocessing.cleaning import clean_common
from src.preprocessing.pipeline import get_pipeline_for_task

SEED = 42
# silhouette compares every point with every other point, so on 40k+ rows it is
# very slow and memory heavy. We compute it on a fixed random sample instead.
SILHOUETTE_SAMPLE = 10_000


def scores(X, labels):
    """Silhouette (higher is better) and Davies-Bouldin (lower is better)."""
    sil = silhouette_score(X, labels, sample_size=min(SILHOUETTE_SAMPLE, len(X)),
                           random_state=SEED)
    db = davies_bouldin_score(X, labels)
    return sil, db


def build_kmeans_pipeline(k):
    # preprocessing (scaling + one-hot) and K-Means in one object,
    # so the same steps are always applied to new data
    return Pipeline([
        ("prep", get_pipeline_for_task("clustering")),
        ("kmeans", KMeans(n_clusters=k, random_state=SEED)),
    ])


def try_k_values(X_train_prep, k_values):
    """Fit K-Means for each k and record inertia, silhouette and Davies-Bouldin."""
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=SEED).fit(X_train_prep)
        sil, db = scores(X_train_prep, km.labels_)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil, "davies_bouldin": db})
        print(f"  k={k:2d}  inertia={km.inertia_:10.0f}  silhouette={sil:.3f}  DB={db:.3f}")
    return pd.DataFrame(rows)


def cluster_profiles(X_raw, labels, is_canceled):
    """Describe each cluster with the original (unscaled) values."""
    df = X_raw.copy()
    df["Cluster"] = labels
    # IsCanceled is NOT used to build the clusters. We only look at it afterwards
    # to see if the segments behave differently.
    df["CancelRate"] = is_canceled.astype(float).values

    num = df.groupby("Cluster")[CLUSTERING_NUMERIC + ["CancelRate"]].mean().round(2)
    num.insert(0, "Size", df["Cluster"].value_counts().sort_index())
    num.insert(1, "SizePct", (num["Size"] / len(df) * 100).round(1))
    # most common value of each categorical column inside every cluster
    for col in CLUSTERING_CATEGORICAL:
        num["Top" + col] = df.groupby("Cluster")[col].agg(lambda s: s.mode().iloc[0])
    return num


def plot_k_scan(k_table, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(k_table["k"], k_table["inertia"], marker="o")
    axes[0].set_title("Elbow (inertia)")
    axes[1].plot(k_table["k"], k_table["silhouette"], marker="o", color="green")
    axes[1].set_title("Silhouette (higher = better)")
    axes[2].plot(k_table["k"], k_table["davies_bouldin"], marker="o", color="red")
    axes[2].set_title("Davies-Bouldin (lower = better)")
    for ax in axes:
        ax.set_xlabel("k (number of clusters)")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_pca(X_prep, labels, path, n_points=8000):
    # PCA only for drawing: squeeze the 21 columns into 2 so we can see the clusters
    pca = PCA(n_components=2, random_state=SEED)
    pts = pca.fit_transform(X_prep)
    sample = pd.Series(range(len(pts))).sample(min(n_points, len(pts)), random_state=SEED)

    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(pts[sample, 0], pts[sample, 1], c=labels[sample], cmap="tab10", s=6, alpha=0.6)
    ax.legend(*sc.legend_elements(), title="Cluster", loc="best", fontsize=8)
    var = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 ({var[0]:.1f}% of variance)")
    ax.set_ylabel(f"PC2 ({var[1]:.1f}% of variance)")
    ax.set_title("K-Means clusters shown on the first 2 principal components")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(df_raw, k=8, out_dir=Path("outputs/clustering"), artifact_dir=Path("artifacts")):
    tables = Path(out_dir) / "tables"
    figures = Path(out_dir) / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    # 1. same cleaning + features as the rest of the team
    df = add_features(clean_common(df_raw, verbose=False))

    # 2-3. split (only the clustering features come back, no target)
    X_train, X_test, _, _ = split_data(df, task="clustering", random_state=SEED)
    print(f"Train rows: {len(X_train):,}  Test rows: {len(X_test):,}")

    model = build_kmeans_pipeline(k)
    model.fit(X_train)                       # preprocessor and K-Means see train only
    X_train_prep = model["prep"].transform(X_train)
    X_test_prep = model["prep"].transform(X_test)
    train_labels = model["kmeans"].labels_
    test_labels = model.predict(X_test)      # assign test rows to the nearest centroid
    print(f"Feature matrix after preprocessing: {X_train_prep.shape[1]} columns")

    # 4. baseline scores
    sil_tr, db_tr = scores(X_train_prep, train_labels)
    sil_te, db_te = scores(X_test_prep, test_labels)
    metrics = pd.DataFrame([
        {"model": f"KMeans baseline (k={k})", "split": "train", "silhouette": sil_tr,
         "davies_bouldin": db_tr, "inertia": model["kmeans"].inertia_},
        {"model": f"KMeans baseline (k={k})", "split": "test", "silhouette": sil_te,
         "davies_bouldin": db_te, "inertia": None},
    ]).round(4)
    metrics.to_csv(tables / "baseline_metrics.csv", index=False)
    print(f"\nBaseline K-Means (k={k})")
    print(f"  train: silhouette={sil_tr:.3f}  DB={db_tr:.3f}")
    print(f"  test : silhouette={sil_te:.3f}  DB={db_te:.3f}")

    # 5. how do the scores change with k? (first look, real tuning is Milestone 2)
    print("\nTrying k = 2..10 on the train set:")
    k_table = try_k_values(X_train_prep, range(2, 11)).round(4)
    k_table.to_csv(tables / "k_scan.csv", index=False)
    plot_k_scan(k_table, figures / "k_scan.png")

    # cluster profiles + PCA picture
    is_canceled = df.loc[X_train.index, "IsCanceled"]
    profiles = cluster_profiles(X_train, train_labels, is_canceled)
    profiles.to_csv(tables / "cluster_profiles.csv")
    plot_pca(X_train_prep, train_labels, figures / "pca_clusters.png")
    print("\nCluster profiles (train set):")
    print(profiles.to_string())

    # 6. save the fitted pipeline so it can be reused without retraining
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    with open(artifact_dir / "kmeans_baseline.pkl", "wb") as f:
        pickle.dump(model, f)
    print(f"\nSaved model -> {artifact_dir / 'kmeans_baseline.pkl'}")
    print(f"Saved tables and figures -> {out_dir}")
    return metrics, k_table, profiles
