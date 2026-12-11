"""Part B task 1: customer segments with K-Means.
Run from repo root:  python src/segments.py
Writes data/processed/orders_model.csv, customer_segments.csv, segments_section.md and models/segmenter.pkl."""
import os
import sys

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import to_md  # noqa: E402

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
CHOSEN_K = 3
FEATURES_CSV = "data/processed/orders_features.csv"
MODEL_CSV = "data/processed/orders_model.csv"
SEGMENTS_CSV = "data/processed/customer_segments.csv"
SEGMENTER_PKL = "models/segmenter.pkl"
SECTION_MD = "data/processed/segments_section.md"


def customer_table(orders):
    """One row per customer_id with the three segmentation columns (constant per customer)."""
    assert (orders.groupby("customer_id")[SEG_COLS].nunique() == 1).all().all()
    return orders.groupby("customer_id")[SEG_COLS].first().reset_index()


def sweep_k(X, ks=range(2, 7)):
    """Inertia and silhouette for each K."""
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        rows.append({"K": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows)


def name_segments(profile):
    """Business names from the profile (mean columns), by simple rules."""
    names = {}
    left = set(profile.index)
    top = profile.loc[list(left), "orders_last_90d"].idxmax()
    names[top] = "Frequent regulars"
    left.discard(top)
    spender = profile.loc[list(left), "avg_order_value_inr"].idxmax()
    names[spender] = "Premium occasional spenders"
    left.discard(spender)
    for s in left:
        names[s] = "New low-frequency users" if len(left) == 1 else f"Other users ({s})"
    return names


def assign_segment(customer_row, bundle):
    """Segment of one customer from its three columns (fallback when the customer is not in the mapping)."""
    X = bundle["scaler"].transform(pd.DataFrame([customer_row])[SEG_COLS])
    return int(bundle["kmeans"].predict(X)[0])


def run():
    orders = pd.read_csv(FEATURES_CSV)
    cust = customer_table(orders)
    assert len(cust) == 1048, len(cust)
    scaler = StandardScaler().fit(cust[SEG_COLS])
    X = scaler.transform(cust[SEG_COLS])

    sweep = sweep_k(X)
    km = KMeans(n_clusters=CHOSEN_K, random_state=42, n_init=10).fit(X)
    cust["segment"] = km.labels_

    mapping = cust[["customer_id", "segment"]]
    model_df = orders.merge(mapping, on="customer_id", how="left")
    assert model_df["segment"].notna().all() and len(model_df) == len(orders)

    profile = cust.groupby("segment")[SEG_COLS].mean()
    profile.insert(0, "customers", cust.groupby("segment").size())
    profile["order_refund_rate_pct"] = 100 * model_df.groupby("segment")["refund_requested"].mean()
    names = name_segments(profile)
    profile.insert(0, "name", pd.Series(names))

    os.makedirs("models", exist_ok=True)
    joblib.dump({"scaler": scaler, "kmeans": km, "names": names, "k": CHOSEN_K, "columns": SEG_COLS}, SEGMENTER_PKL)
    mapping.to_csv(SEGMENTS_CSV, index=False)
    model_df.to_csv(MODEL_CSV, index=False)

    best = sweep.loc[sweep["silhouette"].idxmax()]
    s = sweep.set_index("K")
    section = f"""## 1. Customer segments (K-Means)

Customer table: {len(cust)} customers, columns {SEG_COLS}, standardised (StandardScaler fitted on all customers, a known simplification).

{to_md(sweep, index=False)}

**Choice of K = {CHOSEN_K}.** Silhouette peaks at K={int(best['K'])} ({best['silhouette']:.3f}) and falls sharply for K=4 ({s.loc[4, 'silhouette']:.3f}) and beyond. Inertia drops by {100 * (1 - s.loc[3, 'inertia'] / s.loc[2, 'inertia']):.0f}% from K=2 to K=3 but only {100 * (1 - s.loc[4, 'inertia'] / s.loc[3, 'inertia']):.0f}% from K=3 to K=4, so the elbow is also at K=3. Both measures agree, and three groups are easy to explain to care managers.

### Segment profile
{to_md(profile.rename_axis('segment'))}
"""
    open(SECTION_MD, "w", encoding="utf-8").write(section)
    print(section)


if __name__ == "__main__":
    run()
