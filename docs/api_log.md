# API log (Part F)

Server started locally with:

```
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

All times below are client-side round trips in milliseconds, measured with `time.perf_counter` around each HTTP call. The server loads the model, the embedder and the ticket classifier at start-up, so no timed call includes model loading.

## GET /health

**health** (HTTP 200, 4.5 ms)

Request:
```json
{}
```
Response:
```json
{
  "status": "ok",
  "model_version": "v2"
}
```

## POST /predict-risk

**valid: late order ORD000266** (HTTP 200, 60.2 ms)

Request:
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```
Response:
```json
{
  "order_id": "ORD000266",
  "risk_probability": 0.789485,
  "threshold": 0.2,
  "high_risk": true,
  "model_version": "v2"
}
```

**valid: on-time order ORD000002** (HTTP 200, 32.7 ms)

Request:
```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```
Response:
```json
{
  "order_id": "ORD000002",
  "risk_probability": 0.084559,
  "threshold": 0.2,
  "high_risk": false,
  "model_version": "v2"
}
```

**INVALID: unknown payment_mode and order_hour 99** (HTTP 422, 6.0 ms)

Request:
```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 99,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "Bitcoin",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```
Response:
```json
{
  "detail": [
    {
      "type": "less_than_equal",
      "loc": [
        "body",
        "order_hour"
      ],
      "msg": "Input should be less than or equal to 23",
      "input": 99,
      "ctx": {
        "le": 23
      }
    },
    {
      "type": "literal_error",
      "loc": [
        "body",
        "payment_mode"
      ],
      "msg": "Input should be 'UPI', 'Card', 'Cash on Delivery' or 'Wallet'",
      "input": "Bitcoin",
      "ctx": {
        "expected": "'UPI', 'Card', 'Cash on Delivery' or 'Wallet'"
      }
    }
  ]
}
```

## POST /triage

**valid: late delivery** (HTTP 200, 39.8 ms)

Request:
```json
{
  "text": "my order is very late and the rider is not moving"
}
```
Response:
```json
{
  "category": "late_delivery",
  "confidence": 0.9997
}
```

**valid: payment problem** (HTTP 200, 36.5 ms)

Request:
```json
{
  "text": "money got debited but the order was not confirmed"
}
```
Response:
```json
{
  "category": "payment_failure",
  "confidence": 0.9996
}
```

**INVALID: blank text** (HTTP 422, 5.2 ms)

Request:
```json
{
  "text": "   "
}
```
Response:
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "text"
      ],
      "msg": "Value error, text must not be blank",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```

## POST /ask

**valid: order complaint (new session)** (HTTP 200, 77.9 ms)

Request:
```json
{
  "message": "My order ORD000266 was very late.",
  "session_id": "demo"
}
```
Response:
```json
{
  "session_id": "demo",
  "answer": "Order ORD000266 was delayed by 104 minutes (promised 30, actual 134). Compensation under policy P01: INR 100. [P01]",
  "route": "R2 order id in message",
  "tools_called": [
    "get_order_details",
    "check_delay_compensation"
  ],
  "trace": [
    {
      "thought": "R2 order id in message: look up order ORD000266 first.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Apply policy P01 to the delay of this order.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Observe: pass the tool results to the mock LLM through build_prompt and return its answer.",
      "action": "final_answer",
      "action_input": {
        "context_sources": [
          "P01",
          "ORDER"
        ]
      },
      "observation": "Order ORD000266 was delayed by 104 minutes (promised 30, actual 134). Compensation under policy P01: INR 100. [P01]"
    }
  ],
  "memory": {
    "buffer_tokens": 6,
    "dropped": false,
    "buffer_turns_total": 1,
    "recalled": []
  }
}
```

**valid: follow-up in the same session (remembered order)** (HTTP 200, 110.4 ms)

Request:
```json
{
  "message": "Will I get any compensation for it?",
  "session_id": "demo"
}
```
Response:
```json
{
  "session_id": "demo",
  "answer": "Order ORD000266 was delayed by 104 minutes (promised 30, actual 134). Compensation under policy P01: INR 100. [P01]",
  "route": "R5 remembered order id",
  "tools_called": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ],
  "trace": [
    {
      "thought": "R5 remembered order id: look up order ORD000266 first.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Apply policy P01 to the delay of this order.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "The customer asks about refunds, so check the refund risk too.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.7895,
        "threshold": 0.2,
        "high_risk": true
      }
    },
    {
      "thought": "Observe: pass the tool results to the mock LLM through build_prompt and return its answer.",
      "action": "final_answer",
      "action_input": {
        "context_sources": [
          "P01",
          "ORDER",
          "RISK"
        ]
      },
      "observation": "Order ORD000266 was delayed by 104 minutes (promised 30, actual 134). Compensation under policy P01: INR 100. [P01]"
    }
  ],
  "memory": {
    "buffer_tokens": 31,
    "dropped": false,
    "buffer_turns_total": 3,
    "recalled": [
      {
        "turn": 1,
        "text": "My order ORD000266 was very late.",
        "score": 0.11316130348449241
      }
    ]
  }
}
```

**INVALID: empty message** (HTTP 422, 3.9 ms)

Request:
```json
{
  "message": "",
  "session_id": "demo"
}
```
Response:
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "message"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## Batch versus real-time prediction
| mode | total | per order |
|---|---|---|
| predict_one (100 calls) | 3273 ms | 32.73 ms |
| predict_batch (4000 orders, one call) | 195 ms | 0.049 ms |

Average of 100 `predict_one` calls: **32.73 ms**. One `predict_batch` call over all 4000 orders: **0.20 s**, about 670x cheaper per order. Agreement check on 20 orders: largest |predict_one - predict_batch| = 0.00e+00 (limit 1e-9); the CSV output was written to `data/processed/batch_predictions.csv`.

Use cases:
- **Batch** suits the nightly list of orders to check proactively (for example every order delivered yesterday): nothing is waiting on the answer, and one pass is far cheaper per order.
- **Real time** suits a live chat or care-screen lookup, where one customer or agent needs the risk of one order immediately, and the 100-call average above shows it is fast enough to sit inside a request.
- Both modes use the same code path and model, so a flag in the nightly file and a flag in a live check agree.
