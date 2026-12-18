"""Part F API checks (TestClient; fake embedder and stub classifier keep them fast and offline)."""
import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import text as T


def _fake_embed(texts):





    
    out = np.zeros((len(texts), 384), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in re.findall(r"[a-z]+", t.lower()):
            out[i, int(hashlib.md5(T._stemmer.stem(w).encode()).hexdigest(), 16) % 384] += 1
        out[i] /= (np.linalg.norm(out[i]) or 1)
    return out


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(T, "embed_texts", _fake_embed)
    monkeypatch.setattr(T, "classify_ticket", lambda t: ("late_delivery", 0.9))
    import app
    app.SESSIONS.clear()
    with TestClient(app.app) as c:
        yield c


def _order(oid="ORD000266"):
    df = pd.read_csv("data/processed/orders_clean.csv").set_index("order_id", drop=False)
    d = json.loads(df.loc[[oid]].drop(columns="refund_requested").to_json(orient="records"))[0]
    return d


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "model_version": "v2"}


def test_predict_risk_valid_and_invalid(client):
    r = client.post("/predict-risk", json=_order())
    assert r.status_code == 200
    b = r.json()
    assert 0 <= b["risk_probability"] <= 1 and b["threshold"] in (0.2, 0.3, 0.4, 0.5) and isinstance(b["high_risk"], bool)
    bad = _order()
    bad["payment_mode"], bad["order_hour"] = "Bitcoin", 99
    assert client.post("/predict-risk", json=bad).status_code == 422
    assert client.post("/predict-risk", json={}).status_code == 422


def test_triage_valid_and_invalid(client):
    r = client.post("/triage", json={"text": "my order is very late"})
    assert r.status_code == 200 and set(r.json()) == {"category", "confidence"}
    assert client.post("/triage", json={"text": "   "}).status_code == 422
    assert client.post("/triage", json={}).status_code == 422


def test_ask_keeps_one_memory_per_session(client):
    r1 = client.post("/ask", json={"message": "My order ORD000266 was very late.", "session_id": "a"})
    assert r1.status_code == 200 and "104" in r1.json()["answer"]
    r2 = client.post("/ask", json={"message": "Will I get any compensation for it?", "session_id": "a"})
    assert "ORD000266" in r2.json()["answer"]
    r3 = client.post("/ask", json={"message": "Will I get any compensation for it?", "session_id": "b"})
    assert "ORD000266" not in r3.json()["answer"]
    assert client.post("/ask", json={"message": "", "session_id": "a"}).status_code == 422
    assert client.post("/ask", json={"message": "hi"}).status_code == 422
