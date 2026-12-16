"""Part F runner: python src/run_part_f.py
Starts the API on localhost with uvicorn, sends real requests, times predict_one vs predict_batch and writes docs/api_log.md."""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)
import predict  # noqa: E402
from data import to_md  # noqa: E402

HOST, PORT = "127.0.0.1", 8000
BASE = f"http://{HOST}:{PORT}"
START_CMD = f"python -m uvicorn app:app --host {HOST} --port {PORT}"


def call(method, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            status, payload = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, payload = e.code, e.read()
    ms = (time.perf_counter() - t) * 1000
    return status, json.loads(payload), ms


def order_json(df, oid):
    return json.loads(df.loc[[oid]].drop(columns="refund_requested").to_json(orient="records"))[0]


def block(title, req, resp, status, ms):
    return (f"**{title}** (HTTP {status}, {ms:.1f} ms)\n\nRequest:\n```json\n{json.dumps(req, indent=2)}\n```\n"
            f"Response:\n```json\n{json.dumps(resp, indent=2)}\n```\n")


def main():
    df = pd.read_csv("data/processed/orders_clean.csv").set_index("order_id", drop=False)
    out = ["# API log (Part F)\n",
           f"Server started locally with:\n\n```\n{START_CMD}\n```\n",
           "All times below are client-side round trips in milliseconds, measured with `time.perf_counter` around each HTTP call. The server loads the model, the embedder and the ticket classifier at start-up, so no timed call includes model loading.\n"]
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--host", HOST, "--port", str(PORT)],
                              cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(240):
            try:
                if call("GET", "/health")[0] == 200:
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("server did not start")
        s, r, ms = call("GET", "/health")
        out.append("## GET /health\n\n" + block("health", {}, r, s, ms))

        out.append("## POST /predict-risk\n")
        bad = order_json(df, "ORD000002")
        bad["payment_mode"], bad["order_hour"] = "Bitcoin", 99
        for title, req in [("valid: late order ORD000266", order_json(df, "ORD000266")),
                           ("valid: on-time order ORD000002", order_json(df, "ORD000002")),
                           ("INVALID: unknown payment_mode and order_hour 99", bad)]:
            s, r, ms = call("POST", "/predict-risk", req)
            out.append(block(title, req, r, s, ms))

        out.append("## POST /triage\n")
        for title, req in [("valid: late delivery", {"text": "my order is very late and the rider is not moving"}),
                           ("valid: payment problem", {"text": "money got debited but the order was not confirmed"}),
                           ("INVALID: blank text", {"text": "   "})]:
            s, r, ms = call("POST", "/triage", req)
            out.append(block(title, req, r, s, ms))

        out.append("## POST /ask\n")
        for title, req in [("valid: order complaint (new session)", {"message": "My order ORD000266 was very late.", "session_id": "demo"}),
                           ("valid: follow-up in the same session (remembered order)", {"message": "Will I get any compensation for it?", "session_id": "demo"}),
                           ("INVALID: empty message", {"message": "", "session_id": "demo"})]:
            s, r, ms = call("POST", "/ask", req)
            out.append(block(title, req, r, s, ms))
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()

    # ---------------------------------------------------------------- batch vs real time
    clean = pd.read_csv("data/processed/orders_clean.csv")
    records = clean.drop(columns="refund_requested").head(100).to_dict("records")
    predict.predict_one(records[0])                                    # warm-up (model load)
    times = []
    for rec in records:
        t = time.perf_counter()
        predict.predict_one(rec)
        times.append((time.perf_counter() - t) * 1000)
    one_ms = float(np.mean(times))
    t = time.perf_counter()
    batch = predict.predict_batch("data/processed/orders_clean.csv", "data/processed/batch_predictions.csv")
    batch_s = time.perf_counter() - t
    n = len(clean)
    diffs = [abs(predict.predict_one(rec) - batch["risk_probability"].iloc[i]) for i, rec in enumerate(records[:20])]
    tab = pd.DataFrame({"mode": ["predict_one (100 calls)", f"predict_batch ({n} orders, one call)"],
                        "total": [f"{sum(times):.0f} ms", f"{batch_s * 1000:.0f} ms"],
                        "per order": [f"{one_ms:.2f} ms", f"{batch_s * 1000 / n:.3f} ms"]})
    out.append(f"""## Batch versus real-time prediction
{to_md(tab, index=False)}

Average of 100 `predict_one` calls: **{one_ms:.2f} ms**. One `predict_batch` call over all {n} orders: **{batch_s:.2f} s**, about {one_ms / (batch_s * 1000 / n):.0f}x cheaper per order. Agreement check on 20 orders: largest |predict_one - predict_batch| = {max(diffs):.2e} (limit 1e-9); the CSV output was written to `data/processed/batch_predictions.csv`.

Use cases:
- **Batch** suits the nightly list of orders to check proactively (for example every order delivered yesterday): nothing is waiting on the answer, and one pass is far cheaper per order.
- **Real time** suits a live chat or care-screen lookup, where one customer or agent needs the risk of one order immediately, and the 100-call average above shows it is fast enough to sit inside a request.
- Both modes use the same code path and model, so a flag in the nightly file and a flag in a live check agree.
""")
    open("docs/api_log.md", "w", encoding="utf-8").write("\n".join(out))
    print("wrote docs/api_log.md; predict_one avg %.2f ms; batch %.2f s; max diff %.2e" % (one_ms, batch_s, max(diffs)))


if __name__ == "__main__":
    main()
