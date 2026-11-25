import numpy as np
import pandas as pd

from src.clustering.kmeans_baseline import build_kmeans_pipeline, scores
from src.features.feature_sets import CLUSTERING_CATEGORICAL, CLUSTERING_NUMERIC


def make_fake_bookings(n=300):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "LeadTime": rng.integers(0, 300, n),
        "TotalNights": rng.integers(1, 10, n),
        "TotalGuests": rng.integers(1, 4, n),
        "ADR": rng.uniform(50, 200, n),
        "TotalOfSpecialRequests": rng.integers(0, 3, n),
        "IsRepeatedGuest": rng.integers(0, 2, n),
        "PreviousCancellations": rng.integers(0, 2, n),
        "MarketSegment": rng.choice(["Online TA", "Offline TA/TO", "Direct"], n),
        "CustomerType": rng.choice(["Transient", "Contract"], n),
        "Meal": rng.choice(["BB", "HB"], n),
    })


def test_clustering_features_have_no_outcome_columns():
    used = set(CLUSTERING_NUMERIC + CLUSTERING_CATEGORICAL)
    forbidden = {"IsCanceled", "ReservationStatus", "ReservationStatusDate",
                 "AssignedRoomType", "BookingChanges"}
    assert used.isdisjoint(forbidden)


def test_pipeline_gives_k_clusters_and_valid_scores():
    X = make_fake_bookings()
    model = build_kmeans_pipeline(k=3).fit(X)
    labels = model.predict(X)
    assert set(labels) == {0, 1, 2}

    sil, db = scores(model["prep"].transform(X), labels)
    assert -1 <= sil <= 1
    assert db >= 0
