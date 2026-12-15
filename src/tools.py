"""Part E: four plain-Python tools. Each returns a dictionary; failures return {"error": ...} instead of raising."""
import functools
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import predict  # noqa: E402
import rag  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDERS_PATH = os.path.join(ROOT, "data", "processed", "orders_clean.csv")
ID_PATTERN = re.compile(r"ORD\d{6}")


@functools.lru_cache(maxsize=None)
def _orders():
    return pd.read_csv(ORDERS_PATH).set_index("order_id", drop=False)


def _find(order_id):
    """Return (row, None) or (None, error_dict)."""
    if not isinstance(order_id, str) or not ID_PATTERN.fullmatch(order_id):
        return None, {"error": f"Malformed order ID {order_id!r}: it must be ORD followed by exactly six digits."}
    df = _orders()
    if order_id not in df.index:
        return None, {"error": f"Order {order_id} was not found."}
    return df.loc[order_id], None


def get_order_details(order_id):
    """Look an order up in data/processed/orders_clean.csv.
    Returns order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min,
    order_value_inr and membership_level, or {"error": ...} for a malformed or unknown ID."""
    row, err = _find(order_id)
    if err:
        return err
    return {"order_id": order_id, "city": str(row["city"]), "payment_mode": str(row["payment_mode"]),
            "promised_eta_min": int(row["promised_eta_min"]), "actual_delivery_min": int(row["actual_delivery_min"]),
            "delay_min": int(row["actual_delivery_min"] - row["promised_eta_min"]),
            "order_value_inr": int(row["order_value_inr"]), "membership_level": str(row["membership_level"])}


def check_delay_compensation(order_id):
    """Apply policy P01 exactly: delay >= 60 min -> INR 100, delay >= 30 min -> INR 50, otherwise INR 0.
    Returns order_id, delay_min, compensation_inr and policy_id, or {"error": ...}."""
    d = get_order_details(order_id)
    if "error" in d:
        return d
    delay = d["delay_min"]
    amount = 100 if delay >= 60 else 50 if delay >= 30 else 0
    return {"order_id": order_id, "delay_min": delay, "compensation_inr": amount, "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Refund-risk probability from models/model_v2.pkl (features built by the Part A functions).
    Returns order_id, risk_probability, threshold, high_risk, or {"error": ...}."""
    row, err = _find(order_id)
    if err:
        return err
    order = row.drop("refund_requested").to_dict()
    p = predict.predict_one(order, version="v2")
    return {"order_id": order_id, "risk_probability": round(p, 4), "threshold": predict.RISK_THRESHOLD,
            "high_risk": bool(p >= predict.RISK_THRESHOLD)}


def search_policy(query):
    """Top-3 policy chunks for a query (Part D retrieval): {"results": [{chunk_id, text, score}, ...]}."""
    if not isinstance(query, str) or not query.strip():
        return {"error": "Empty query."}
    return {"results": rag.retrieve(query, k=3)}
