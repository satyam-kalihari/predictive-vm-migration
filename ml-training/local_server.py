import json
import os
import pickle
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request

app = Flask(__name__)

MODEL_DIR = Path(__file__).resolve().parent.parent / "results" / "local_model"
MODEL_PATH = MODEL_DIR / "model.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"

model = None
scaler = None
request_count = 0
overload_count = 0
safe_count = 0


DASHBOARD_HTML = """
<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>VM Migration — Live Inference Dashboard</title>
    <style>
        :root {
            --bg-0: #0b1020;
            --bg-1: #121a2b;
            --bg-2: #1a2238;
            --text: #e9efff;
            --muted: #9bb0d0;
            --accent-a: #38bdf8;
            --accent-b: #22c55e;
            --danger: #f43f5e;
            --safe: #34d399;
            --card-border: #2a3550;
        }
        * { box-sizing: border-box; }
        body {
            margin: 0;
            min-height: 100vh;
            color: var(--text);
            font-family: "Segoe UI", "Trebuchet MS", sans-serif;
            background:
                radial-gradient(1000px 500px at -10% -10%, rgba(56, 189, 248, 0.22), transparent 55%),
                radial-gradient(900px 500px at 110% 0%, rgba(244, 63, 94, 0.20), transparent 50%),
                linear-gradient(160deg, var(--bg-0), var(--bg-1) 50%, var(--bg-2));
            display: grid;
            place-items: center;
            padding: 24px;
        }
        .wrap {
            width: min(1080px, 100%);
        }
        h1 {
            margin: 0 0 8px;
            font-size: clamp(1.5rem, 3vw, 2.2rem);
            letter-spacing: 0.2px;
        }
        p {
            margin: 0 0 20px;
            color: var(--muted);
        }
        .cards {
            display: grid;
            gap: 14px;
            grid-template-columns: repeat(4, minmax(170px, 1fr));
        }
        .card {
            border: 1px solid var(--card-border);
            border-radius: 14px;
            background: rgba(9, 14, 27, 0.7);
            box-shadow: 0 10px 28px rgba(3, 7, 16, 0.35);
            padding: 16px;
        }
        .label {
            color: var(--muted);
            font-size: 0.92rem;
            margin-bottom: 8px;
        }
        .value {
            font-size: clamp(1.5rem, 2.8vw, 2.2rem);
            font-weight: 700;
            line-height: 1.2;
        }
        .v-total { color: var(--accent-a); }
        .v-alert { color: var(--danger); }
        .v-safe { color: var(--safe); }
        .v-rate { color: var(--accent-b); }
        @media (max-width: 860px) {
            .cards { grid-template-columns: repeat(2, minmax(170px, 1fr)); }
        }
        @media (max-width: 480px) {
            .cards { grid-template-columns: 1fr; }
        }
    </style>
</head>
<body>
    <main class="wrap">
        <h1>VM Migration — Live Inference Dashboard</h1>
        <p>Real-time summary from the local Flask inference server.</p>
        <section class="cards">
            <article class="card">
                <div class="label">Total Predictions</div>
                <div id="total" class="value v-total">0</div>
            </article>
            <article class="card">
                <div class="label">Overload Alerts</div>
                <div id="alerts" class="value v-alert">0</div>
            </article>
            <article class="card">
                <div class="label">Safe Readings</div>
                <div id="safe" class="value v-safe">0</div>
            </article>
            <article class="card">
                <div class="label">Alert Rate</div>
                <div id="rate" class="value v-rate">0.0%</div>
            </article>
        </section>
    </main>

    <script>
        async function refreshStats() {
            const res = await fetch('/stats', { cache: 'no-store' });
            const s = await res.json();
            document.getElementById('total').textContent = s.total_predictions.toLocaleString();
            document.getElementById('alerts').textContent = s.overload_alerts.toLocaleString();
            document.getElementById('safe').textContent = s.safe_readings.toLocaleString();
            document.getElementById('rate').textContent = `${s.alert_rate.toFixed(1)}%`;
        }
        refreshStats();
        setInterval(refreshStats, 1500);
    </script>
</body>
</html>
"""


def load_model_artifacts():
    global model, scaler
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Missing model artifacts in {MODEL_DIR}. Run train_local.py first."
        )

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/")
def dashboard():
    return DASHBOARD_HTML


@app.get("/stats")
def stats_endpoint():
    alert_rate = (overload_count / request_count * 100.0) if request_count > 0 else 0.0
    return jsonify(
        {
            "total_predictions": request_count,
            "overload_alerts": overload_count,
            "safe_readings": safe_count,
            "alert_rate": alert_rate,
        }
    )


@app.post("/predict")
def predict():
    global request_count, overload_count, safe_count

    payload = request.get_json(force=True, silent=False)
    features = payload.get("features")
    if not isinstance(features, list) or len(features) != 10:
        return jsonify({"error": "features must be a list of length 10"}), 400

    arr = np.array(features, dtype=float).reshape(1, -1)
    scaled = scaler.transform(arr)

    pred = int(model.predict(scaled)[0])
    if hasattr(model, "classes_") and len(model.classes_) == 1:
        prob = 1.0 if int(model.classes_[0]) == 1 else 0.0
    else:
        prob = float(model.predict_proba(scaled)[0][1])

    request_count += 1
    cpu = float(features[0])
    ram = float(features[1])
    status = "[OVERLOAD]" if prob >= 0.75 else "[SAFE]"
    if prob >= 0.75:
        overload_count += 1
    else:
        safe_count += 1
    print(f"[{request_count:4d}]  CPU={cpu:5.1f}%  RAM={ram:5.1f}%  prob={prob:0.3f}  {status}", flush=True)

    return jsonify({"overload_probability": prob, "prediction": pred})


if __name__ == "__main__":
    print("=" * 68)
    print("VM Migration Local Inference Server")
    print("=" * 68)
    load_model_artifacts()
    print("Model loaded successfully!")
    print("Server starting at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
