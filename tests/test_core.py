"""Fast checks for Parts A-C. Run from the repo root after the pipeline scripts:  pytest -q"""
import re

import numpy as np
import pandas as pd
import pytest

from data import clean_orders, read_orders, read_tickets
from features import DISTANCE_LABELS, MEMBERSHIP_ORDER, build_features
from text import clean_text, preprocess, tfidf_manual


@pytest.fixture(scope="module")
def clean():
    return clean_orders(read_orders("data/raw/orders.csv"))


def test_clean_orders_contract(clean):
    assert len(clean) == 4000
    assert clean.isna().sum().sum() == 0
    assert clean["order_id"].is_unique
    assert str(clean["order_date"].dtype).startswith("datetime")
    assert clean["is_high_value_order"].dtype == bool


def test_build_features_columns(clean):
    f = build_features(clean)
    needed = ["order_month", "order_dayofweek", "is_weekend", "delay_min", "delay_ratio", "value_per_item",
              "distance_band", "membership_level_code", "order_id", "customer_id", "refund_requested"]
    assert all(c in f.columns for c in needed)
    assert f["distance_band"].isin(DISTANCE_LABELS).all()
    assert any(c.startswith("payment_mode_") for c in f.columns)
    assert not f.isna().any().any()


def test_membership_order_is_basic_silver_gold():
    assert MEMBERSHIP_ORDER["Basic"] < MEMBERSHIP_ORDER["Silver"] < MEMBERSHIP_ORDER["Gold"]


def test_segments_cover_all_customers():
    seg = pd.read_csv("data/processed/customer_segments.csv")
    model = pd.read_csv("data/processed/orders_model.csv")
    assert len(seg) == 1048 and seg["customer_id"].is_unique
    assert model["segment"].notna().all() and len(model) == 4000


def test_clean_text_removes_artifacts_on_all_tickets():
    bad = re.compile(r"https?|www|@|#|\d|[^\w\s]|ord\d|_")
    for t in read_tickets("data/raw/tickets.csv")["ticket_text"]:
        assert not bad.search(" ".join(clean_text(t))), t


def test_clean_text_specific_case():
    assert clean_text("Order #ORD000123 LATE!!! see https://x.io/1 @help #bad 30 min") == ["late", "see", "min"]


def test_preprocess_keeps_negation():
    assert "not" in preprocess("my order has not arrived").split()


def test_tfidf_manual_formula():
    corpus = ["a b b", "a c", "d"]
    assert tfidf_manual(corpus, 0, "b") == pytest.approx((2 / 3) * np.log(3 / 1))
    assert tfidf_manual(corpus, 0, "zzz") == 0.0


def test_risk_threshold_is_in_cost_table_grid():
    import predict
    assert predict.RISK_THRESHOLD in (0.2, 0.3, 0.4, 0.5)


def test_predict_one_matches_predict_batch(tmp_path):
    import predict
    df = pd.read_csv("data/processed/orders_clean.csv")
    out = predict.predict_batch("data/processed/orders_clean.csv", str(tmp_path / "p.csv"))
    assert len(out) == len(df)
    for i, row in enumerate(df.drop(columns="refund_requested").head(20).to_dict("records")):
        assert abs(predict.predict_one(row) - out["risk_probability"].iloc[i]) < 1e-9
    reread = pd.read_csv(tmp_path / "p.csv")
    assert np.allclose(reread["risk_probability"], out["risk_probability"], atol=1e-6)


def test_load_model_both_versions():
    import predict
    assert predict.load_model("v1")["version"] == "v1"
    assert predict.load_model("v2")["version"] == "v2"
    with pytest.raises(ValueError):
        predict.load_model("v9")


def test_classify_ticket_late_delivery():
    import text
    if text.CHOSEN_CLASSIFIER == "mlp":
        pytest.importorskip("torch")
        pytest.importorskip("sentence_transformers")
    cat, conf = text.classify_ticket("my order has not arrived and it is late")
    assert cat == "late_delivery" and 0 < conf <= 1
    assert text.classify_ticket("   ") == ("unknown", 0.0)
