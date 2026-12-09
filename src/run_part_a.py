"""Part A runner: python src/run_part_a.py  (from repo root)
Writes data/processed/orders_clean.csv, orders_features.csv, docs/data_audit.md, docs/eda_findings.md."""
import os
import sys
import platform

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import read_orders, audit_orders, clean_orders, iqr_fences, to_md  # noqa: E402
from features import build_features, DISTANCE_EDGES, DISTANCE_LABELS  # noqa: E402


RAW = "data/raw/orders.csv"
PROC = "data/processed"
os.makedirs(PROC, exist_ok=True)
os.makedirs("docs", exist_ok=True)

raw = read_orders(RAW)
a = audit_orders(raw)
clean = clean_orders(raw)
assert len(clean) == 4000, len(clean)
assert clean.isna().sum().sum() == 0
assert clean["order_id"].is_unique
clean.to_csv(f"{PROC}/orders_clean.csv", index=False)

feats = build_features(clean)
assert feats["distance_band"].isin(DISTANCE_LABELS).all()
assert feats["membership_level_code"].notna().all()
feats.to_csv(f"{PROC}/orders_features.csv", index=False)

dedup = raw.drop_duplicates()                      # EDA on unfilled values, duplicates removed
q1, q3, lo, hi = iqr_fences(dedup["order_value_inr"])
n_high = int(clean["is_high_value_order"].sum())
rating_med = float(dedup["restaurant_rating"].median())
age_med = float(dedup["customer_age"].median())

# ------------------------------------------------------------- data_audit.md
audit = f"""# Data audit (orders.csv)

Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}.

## Raw shape
{a['shape'][0]} rows x {a['shape'][1]} columns. Fully duplicated rows: **{a['duplicate_rows']}**.

## Data types
{to_md(a['dtypes'].rename('dtype').rename_axis('column'))}

## Missing values per column (raw)
{to_md(a['missing'][a['missing'] > 0].rename('missing').rename_axis('column'))}

(All other columns have 0 missing values.)

## describe() of numeric columns (raw)
{to_md(a['describe'].T.rename_axis('column'))}

## Cleaning choices
- **Duplicates:** {a['duplicate_rows']} exact duplicate rows removed, first occurrence kept -> {len(clean)} unique orders.
- **order_date:** parsed with explicit format `%d-%m-%Y` (a day-first text date would be silently misread by a default parser).
- **restaurant_rating:** missing filled with the **median** ({rating_med}). Median chosen because it is robust to the few extreme ratings and matches a typical rating; mean and median are almost equal here, so the choice is low-risk.
- **customer_age:** missing filled with the **median** ({age_med}). Median is robust and gives a realistic integer-like age; imputing does not create ages outside 18-65.
- **is_high_value_order:** True when order_value_inr is outside [{lo:.1f}, {hi:.1f}] (1.5 x IQR rule, Q1={q1:.1f}, Q3={q3:.1f}). {n_high} orders flagged ({n_high / len(clean):.1%}). **Flagged, not deleted:** only 8 values are injected errors; the rest are genuine high-spend customers (the 'premium' customer type), so deleting them would remove real behaviour and bias the model towards cheap orders. The flag lets the model and humans use the information.

## Feature engineering notes
- **distance_band edges:** {DISTANCE_EDGES} with labels {DISTANCE_LABELS}; lowest edge included, the top edge is above the generator's 14 km clip, so every row lands in a band.
- **membership_level_code:** explicit mapping Basic=0, Silver=1, Gold=2. An alphabetical integer encoding would give Basic=0, Gold=1, Silver=2, which places Gold below Silver. A model or distance measure would then see a false ordering of the tiers.
- **No scaling in build_features:** scaling statistics (mean/std) must come from the training rows only. Fitting a scaler here would use test rows to compute those statistics and leak information, so scaling is done inside the Part B pipeline after the split. Known simplification: the cleaning statistics (medians, IQR fences) and, in Part B, the segmentation are computed on all rows by design.
- **One-hot columns** use fixed category lists, so a single order at serving time gets the same columns as the training table.

## Output check
clean_orders: {len(clean)} rows, {int(clean.isna().sum().sum())} missing cells, order_id unique = {clean['order_id'].is_unique}.
build_features: {feats.shape[1]} columns.
"""
open("docs/data_audit.md", "w", encoding="utf-8").write(audit)

# ----------------------------------------------------------- eda_findings.md
cols4 = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]
five = pd.DataFrame({c: dedup[c].quantile([0, .25, .5, .75, 1]).values for c in cols4},
                    index=["min", "Q1", "median", "Q3", "max"]).T.rename_axis("column")
skew = dedup[cols4].skew().rename("skewness")
most = skew.abs().idxmax()
out_rows = []
for c in cols4:
    q1c, q3c, l, h = iqr_fences(dedup[c])
    out_rows.append({"column": c, "lower_fence": l, "upper_fence": h,
                     "outliers": int(((dedup[c] < l) | (dedup[c] > h)).sum())})
num = dedup.select_dtypes("number")
corr = num.corr()["refund_requested"].drop("refund_requested")
corr = corr.reindex(corr.abs().sort_values(ascending=False).index).rename("corr_with_refund").rename_axis("column")


def rate(col):
    g = dedup.groupby(col)["refund_requested"].agg(orders="count", refund_rate_pct=lambda s: 100 * s.mean())
    return to_md(g.rename_axis(col))


eda = f"""# EDA findings

Computed on the {len(dedup)} unique orders (duplicates removed, missing values left missing, not filled).

## (a) Five-number summaries
{to_md(five)}

Skewness:
{to_md(skew.rename_axis('column'))}

Most skewed: **{most}** (skewness {skew[most]:.2f}). Reason: its maximum ({five.loc[most, 'max']:.1f}) is {five.loc[most, 'max'] / five.loc[most, 'median']:.1f}x its median ({five.loc[most, 'median']:.1f}), so a long tail on the right pulls the mean above the median.

## (b) Outliers by the 1.5 x IQR rule
{to_md(pd.DataFrame(out_rows), index=False)}

## (c) Correlation with refund_requested (sorted by absolute value)
{to_md(corr)}

## (d) Refund rate (%) by group
**city_tier**

{rate('city_tier')}

**payment_mode**

{rate('payment_mode')}

**weather**

{rate('weather')}
"""
open("docs/eda_findings.md", "w", encoding="utf-8").write(eda)
print("Part A done:", clean.shape, feats.shape)
