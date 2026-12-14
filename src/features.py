"""Part A: feature engineering on cleaned orders. No scaling here (done inside modelling in Part B)."""
import pandas as pd

MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}

# Fixed category lists so one-hot columns are identical for a single row at serving time.
NOMINAL_CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"],
    "payment_mode": ["UPI", "Card", "Cash on Delivery", "Wallet"],
    "weather": ["Clear", "Rain"],
}

# Covers delivery_distance_km range 0.4 - 14 (generator clips to this); right edge inclusive.
DISTANCE_EDGES = [0, 2, 4, 6, 8, 10, 14.0001]
DISTANCE_LABELS = ["0-2km", "2-4km", "4-6km", "6-8km", "8-10km", "10km+"]


def build_features(df):
    """Return a new DataFrame with all cleaned columns plus engineered features."""
    out = df.copy()
    dt = pd.to_datetime(out["order_date"])
    out["order_month"] = dt.dt.month
    out["order_dayofweek"] = dt.dt.day_of_week
    out["is_weekend"] = (dt.dt.day_of_week >= 5).astype(int)

    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    out["distance_band"] = pd.cut(out["delivery_distance_km"], bins=DISTANCE_EDGES,
                                  labels=DISTANCE_LABELS, include_lowest=True).astype(str)

    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_ORDER)

    for col, cats in NOMINAL_CATEGORIES.items():
        for c in cats:
            out[f"{col}_{c}"] = (out[col] == c).astype(int)
    return out
