"""Refund-risk prediction (Parts B and F): load_model, predict_one, predict_batch.
RISK_THRESHOLD is rewritten by `python src/train.py` to the cheapest threshold of the cost table."""
import functools
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import build_features  # noqa: E402
from segments import assign_segment  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RISK_THRESHOLD = 0.2
MODEL_FILES = {"v1": "models/model_v1.pkl", "v2": "models/model_v2.pkl"}


@functools.lru_cache(maxsize=None)
def load_model(version="v2"):
    """Load a saved bundle {'model', 'features', 'version', ...} for 'v1' or 'v2'."""
    if version not in MODEL_FILES:
        raise ValueError(f"unknown model version {version!r}; use one of {list(MODEL_FILES)}")
    return joblib.load(os.path.join(ROOT, MODEL_FILES[version]))


@functools.lru_cache(maxsize=None)
def _segmenter():
    return joblib.load(os.path.join(ROOT, "models", "segmenter.pkl"))


@functools.lru_cache(maxsize=None)
def _segment_map():
    m = pd.read_csv(os.path.join(ROOT, "data", "processed", "customer_segments.csv"))
    return dict(zip(m["customer_id"], m["segment"]))


def _segments(df):
    """Look up each customer's segment; fall back to the fitted K-Means for unseen customers."""
    mapping = _segment_map()
    seg = df["customer_id"].map(mapping)
    bundle = _segmenter()
    for i in seg.index[seg.isna()]:
        seg.loc[i] = assign_segment(df.loc[i, bundle["columns"]].to_dict(), bundle)
    return seg.astype(int)


def _design_matrix(df, bundle):
    """Cleaned orders -> model input columns, using the Part A feature functions."""
    f = build_features(df.reset_index(drop=True))
    seg = _segments(f)
    for k in range(_segmenter()["k"]):
        f[f"segment_{k}"] = (seg == k).astype(int)
    return f[bundle["features"]]


def _proba(df, version):
    bundle = load_model(version)
    return bundle["model"].predict_proba(_design_matrix(df, bundle))[:, 1]


def predict_one(order_dict, version="v2"):
    """Risk probability (float) for one cleaned order (all columns except refund_requested)."""
    return float(_proba(pd.DataFrame([order_dict]), version)[0])


def predict_batch(input_csv, output_csv, version="v2"):
    """Score a CSV of cleaned orders; write order_id, risk_probability, high_risk to output_csv and return it."""
    df = pd.read_csv(input_csv)
    p = _proba(df, version)
    out = pd.DataFrame({"order_id": df["order_id"], "risk_probability": p,
                        "high_risk": p >= RISK_THRESHOLD})
    out.to_csv(output_csv, index=False)
    return out
