# Section 5: Clustering Baseline (K-Means)

**Author:** Ahmed Ahmed Reda (`shorbagy22`)
**Task:** Clustering baseline for Milestone 1
**Code:** `src/clustering/kmeans_baseline.py`
**Run:** `python main.py cluster --algorithm kmeans`

---

## 1. Goal

Find natural groups (segments) of bookings in the City Hotel data without
giving the model any answer. There is no target here. The model only sees
booking attributes and groups similar bookings together.

For Milestone 1 we run one untuned algorithm (K-Means with default settings)
and report first results. Tuning and the other algorithms come in Milestone 2.

## 2. Analysis point

We describe a booking **at the moment it is confirmed** (same point as the
classification task in Section 2). So we can only use information that is
known at that time. Anything that happens later (cancellation, check-in,
changes) is not allowed.

## 3. Features used

We reuse the clustering feature set from `src/features/feature_sets.py`.

| Feature | Type | Why we use it |
|---|---|---|
| LeadTime | numeric | early planners vs last-minute bookers |
| TotalNights | numeric (derived) | short trip vs long stay |
| TotalGuests | numeric (derived) | solo / couple / family / group |
| ADR | numeric | price level of the booking (agreed at booking time) |
| TotalOfSpecialRequests | numeric | how engaged the guest is |
| IsRepeatedGuest | binary | loyal guest or new guest |
| PreviousCancellations | numeric | guest history, known before this booking |
| MarketSegment | categorical | how the booking was sold (online TA, corporate, ...) |
| CustomerType | categorical | transient, contract, group, ... |
| Meal | categorical | meal package chosen |

Total: 7 numeric + 3 categorical columns, which become **21 columns** after
one-hot encoding.

## 4. Leakage check for clustering

Even without a target, clustering can still "cheat" if we give it columns
that contain the final result. Then the groups would just be "canceled" vs
"not canceled" and that is not a real discovery.

| Column | Used? | Reason |
|---|---|---|
| IsCanceled | No | this is the outcome; clusters must not be built on it |
| ReservationStatus | No | Canceled / Check-Out / No-Show = the outcome again |
| ReservationStatusDate | No | date of cancellation or checkout, known only at the end |
| AssignedRoomType | No | decided at check-in, not at booking |
| BookingChanges | No | keeps counting until check-in or cancellation |
| RequiredCarParkingSpaces | No | mostly filled when the guest arrives (canceled = almost always 0) |
| Country | No | often corrected at check-in, and too many values for distances |
| Agent, Company | No | ID codes with hundreds of values; distances between IDs mean nothing |
| ArrivalDate columns | No | we want guest/booking types, not calendar dates |

Other leakage points we took care of:

- The preprocessor (median, scaler, one-hot categories) is fitted on the
  **train split only**, then reused on the test split.
- `IsCanceled` is used **only after** the clusters are made, as an extra
  column in the profile table to see if segments behave differently. It is
  never passed to K-Means and never used to choose k.
- Duplicates were already removed in cleaning (Section 2), so the same
  booking cannot be in both train and test.

## 5. Preprocessing

Same pipeline as the rest of the team (`src/preprocessing/pipeline.py`):

- numeric: fill missing with the median, then `StandardScaler`
- categorical: fill missing with "None", then one-hot encoding (categories
  under 1% are grouped together)

Scaling matters a lot for K-Means because it uses Euclidean distance. Without
it, LeadTime (0 to 600) and ADR (0 to 500) would control everything and
IsRepeatedGuest (0 or 1) would be ignored.

The preprocessor and K-Means are put in one sklearn `Pipeline` and saved to
`artifacts/kmeans_baseline.pkl`, so new bookings get exactly the same steps.

## 6. Data and split

- 79,330 rows, then 53,274 after removing duplicates and zero-guest rows
- same 80/20 split as the team (`random_state=42`)
  - train: 42,619 rows (K-Means is fitted here)
  - test: 10,655 rows (only used to check that the clusters also work on
    unseen bookings)

## 7. Baseline model

`KMeans(n_clusters=8, random_state=42)`, which uses the sklearn default k=8
and default settings for everything else (k-means++ start). We did not tune
anything yet. That is the point of a baseline.

## 8. Results

Metrics:

- **Silhouette** (-1 to 1, higher is better): how close each point is to its
  own cluster compared with the nearest other cluster. Computed on a fixed
  random sample of 10,000 rows because the full version compares every pair
  of points (about 900 million pairs on the train set).
- **Davies-Bouldin** (0 and up, lower is better): how compact clusters are
  compared with how far apart they are.

| Model | Split | Silhouette | Davies-Bouldin |
|---|---|---|---|
| K-Means baseline (k=8) | train | 0.161 | 1.443 |
| K-Means baseline (k=8) | test | 0.163 | 1.424 |

Train and test scores are almost the same, so the clusters are stable and not
just fitted to the train rows. The silhouette of about 0.16 is low. This means
the groups overlap a lot, which is normal for booking data: customers change
gradually from one type to another, with no sharp borders.

## 9. First look at the number of clusters

We also ran K-Means for k = 2 to 10 on the train set
(`outputs/clustering/tables/k_scan.csv`, `figures/k_scan.png`).

| k | Inertia | Silhouette | Davies-Bouldin |
|---|---|---|---|
| 2 | 296,561 | 0.582 | 0.917 |
| 3 | 258,827 | 0.171 | 1.745 |
| 4 | 233,668 | 0.175 | 1.608 |
| 5 | 210,542 | 0.178 | 1.345 |
| 6 | 203,283 | 0.180 | 1.225 |
| 7 | 186,000 | 0.196 | 1.209 |
| 8 | 168,350 | 0.161 | 1.443 |
| 9 | 163,740 | 0.158 | 1.532 |
| 10 | 156,935 | 0.153 | 1.532 |

What we noticed:

- **k=2 looks best on paper but is not useful.** It only separates repeated
  guests (1,323 rows, 3%) from everybody else. `IsRepeatedGuest` is a rare 0/1
  column, so after standard scaling the "1" becomes about +5.6. That is a huge
  distance, and K-Means splits on it first. So a high silhouette does not
  always mean a meaningful clustering.
- From k=3 upward, **k=7** has the best silhouette (0.196) and the lowest
  Davies-Bouldin (1.209).
- The elbow curve has no sharp bend, which again shows the data has no clear
  natural groups.

This is only a first look. The final k will be chosen in Milestone 2 with all
the criteria together.

## 10. Cluster interpretation (baseline, k=8, train set)

Full table: `outputs/clustering/tables/cluster_profiles.csv`.
Cancel rate is shown only to describe the clusters. It was not used to make them.

| Cluster | Size | What stands out | Name we give it | Cancel rate |
|---|---|---|---|---|
| 0 | 20.8% | Offline TA/TO, low price (86), few requests | Tour-operator budget bookings | 17% |
| 1 | 31.4% | Online TA, ~2 guests, average price (113) | Standard online couples | 33% |
| 2 | 13.0% | booked ~229 days ahead | Early planners | 44% |
| 3 | 0.1% | 56 repeated guests with ~8 previous cancellations | Outliers (heavy cancellation history) | 16% |
| 4 | 3.0% | repeated guests, corporate, booked ~12 days ahead, cheap (67) | Loyal business guests | 11% |
| 5 | 11.4% | ~3.3 guests, highest price (171) | Families / groups | 40% |
| 6 | 6.7% | ~8 nights | Long stays | 42% |
| 7 | 13.6% | ~2.2 special requests | Engaged guests with many requests | 19% |

Interesting points:

- The segments are easy to explain in hotel terms, so K-Means found real
  patterns even with a low silhouette.
- Cancel rates go from 11% to 44% between clusters, although K-Means never
  saw `IsCanceled`. Engaged and loyal guests cancel less, while early planners
  and long stays cancel more. This fits the EDA findings.
- Cluster 3 is very small (56 rows) and exists only because
  `PreviousCancellations` has a long tail (a few guests have 11 to 26). This
  shows that K-Means is sensitive to outliers.

The PCA plot (`outputs/clustering/figures/pca_clusters.png`) shows the
clusters on the first two principal components (21.8% + 15.3% = 37% of the
variance). The repeated-guest clusters (3 and 4) sit far to the left, and the
other clusters overlap in one big cloud. That matches the low silhouette.
PCA is used here only for drawing, not for the clustering itself.

## 11. Problems found and plan for Milestone 2

Problems:

1. Skewed columns (LeadTime, ADR, PreviousCancellations) and rare binary
   columns get too much weight after standard scaling.
2. A small outlier cluster appears (cluster 3).

Plan:

- Try a `log1p` transform on the skewed columns, and clip
  PreviousCancellations, then compare scores.
- Tune K-Means: k from 2 to 10, `n_init`, choosing with silhouette +
  Davies-Bouldin + elbow + whether the clusters can be explained.
- Add **Agglomerative clustering** (Ward linkage) on a random sample of about
  5,000 rows, because full hierarchical clustering on 42k rows needs too much
  memory. Include a dendrogram.
- Add **DBSCAN** (tune `eps` with a k-distance plot and `min_samples`). It
  can also mark outliers like cluster 3 as noise.
- Add **Gaussian Mixture Model** (tune number of components and covariance
  type with BIC).
- Compare baseline vs tuned results for all algorithms in one table.
- Never use `IsCanceled` to choose any clustering parameter.

## 12. Files

| File | What it is |
|---|---|
| `src/clustering/kmeans_baseline.py` | all clustering code |
| `main.py` (`cluster` command) | runs it from the command line |
| `tests/test_clustering.py` | checks no outcome column is used, and the pipeline works |
| `outputs/clustering/tables/baseline_metrics.csv` | silhouette / DB for train and test |
| `outputs/clustering/tables/k_scan.csv` | scores for k = 2..10 |
| `outputs/clustering/tables/cluster_profiles.csv` | average values per cluster |
| `outputs/clustering/figures/k_scan.png` | elbow, silhouette, DB plots |
| `outputs/clustering/figures/pca_clusters.png` | 2D PCA view of clusters |
| `artifacts/kmeans_baseline.pkl` | saved pipeline (not in git, made by the run command) |
