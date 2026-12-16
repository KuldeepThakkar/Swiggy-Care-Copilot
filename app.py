"""Part F: FastAPI service for the Swiggy Care Copilot (localhost only).
Start:  python -m uvicorn app:app --host 127.0.0.1 --port 8000
Endpoints: GET /health, POST /predict-risk, POST /triage, POST /ask. Invalid payloads are rejected with HTTP 422."""
import datetime
import os
import sys
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, Field, field_validator

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
import agent  # noqa: E402
import predict  # noqa: E402
import text as T  # noqa: E402
from memory import Memory  # noqa: E402

MODEL_VERSION = "v2"
SESSIONS = {}          # one Memory per session_id


@asynccontextmanager
async def lifespan(app):
    """Warm up the model, the embedder and the ticket classifier so the first request is not slow."""
    try:
        predict.load_model(MODEL_VERSION)
        T.embed_texts(["warm up"])
        T.classify_ticket("warm up")
    except Exception as e:  # the service still starts; the first call will report the real problem
        print("warm-up warning:", e)
    yield


app = FastAPI(title="Swiggy Care Copilot", version="1.0", lifespan=lifespan)


class OrderIn(BaseModel):
    """A cleaned order (every column of data/processed/orders_clean.csv except refund_requested)."""
    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_date: str = Field(description="YYYY-MM-DD")
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1, le=50)
    order_value_inr: int = Field(ge=0)
    delivery_distance_km: float = Field(ge=0, le=50)
    promised_eta_min: int = Field(ge=1)
    actual_delivery_min: int = Field(ge=1)
    restaurant_rating: float = Field(ge=1, le=5)
    customer_age: float = Field(ge=0, le=120)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: int = Field(ge=0)
    is_high_value_order: bool = False

    @field_validator("order_date")
    @classmethod
    def _iso_date(cls, v):
        datetime.date.fromisoformat(v)
        return v


class TriageIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v):
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class AskIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(min_length=1, max_length=100)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict-risk")
def predict_risk(order: OrderIn):
    try:
        p = predict.predict_one(order.model_dump(), version=MODEL_VERSION)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"prediction failed: {e}")
    return {"order_id": order.order_id, "risk_probability": round(p, 6), "threshold": predict.RISK_THRESHOLD,
            "high_risk": bool(p >= predict.RISK_THRESHOLD), "model_version": MODEL_VERSION}


@app.post("/triage")
def triage(body: TriageIn):
    category, confidence = T.classify_ticket(body.text)
    return {"category": category, "confidence": round(confidence, 4)}


@app.post("/ask")
def ask(body: AskIn):
    memory = SESSIONS.setdefault(body.session_id, Memory())
    try:
        r = agent.run_agent(body.message, memory)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"agent failed: {e}")
    return jsonable_encoder({"session_id": body.session_id, "answer": r["answer"], "route": r["route"],
                             "tools_called": r["tools_called"], "trace": r["trace"], "memory": r["memory"]})
