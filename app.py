# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
# reload trigger: model updated with f1

"""
IMDb Rating Predictor --- Flask Backend
Run:  python app.py
API endpoints:
  POST /predict   -> { rating, confidence, breakdown }
  GET  /stats     -> model statistics
  GET  /genres    -> list of valid genres / seasons / tiers
"""

import pickle
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os

app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)

# ── Load model ────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "imdb_model.pkl")

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Model not found! Run  python model_train.py  first."
        )
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

try:
    MODEL = load_model()
    print("[OK] Model loaded successfully.")
except FileNotFoundError as e:
    print(f"[WARN] {e}")
    MODEL = None


# ── Helper: build feature vector ─────────────────────────────────────────────
def build_features(data: dict) -> np.ndarray:
    le_genre  = MODEL["le_genre"]
    le_dir    = MODEL["le_dir"]
    le_season = MODEL["le_season"]

    genre_enc   = le_genre.transform([data["genre"]])[0]
    dir_enc     = le_dir.transform([data["director_tier"]])[0]
    season_enc  = le_season.transform([data["season_release"]])[0]
    log_budget  = np.log1p(float(data["budget_million"]))
    log_votes   = np.log1p(float(data.get("num_votes", 50000)))

    features = np.array([[
        genre_enc,
        log_budget,
        float(data["runtime_minutes"]),
        float(data["release_year"]),
        log_votes,
        dir_enc,
        float(data["cast_star_power"]),
        float(data["num_awards_won"]),
        int(data["is_sequel"]),
        int(data["is_adaptation"]),
        season_enc,
        int(data["production_co_tier"]),
    ]])
    return features


# ── Helper: rating label ──────────────────────────────────────────────────────
def rating_label(r: float) -> dict:
    if r >= 8.5:
        return {"label": "Masterpiece", "color": "#FFD700", "emoji": "🏆"}
    if r >= 7.5:
        return {"label": "Great", "color": "#4CAF50", "emoji": "⭐"}
    if r >= 6.5:
        return {"label": "Good", "color": "#8BC34A", "emoji": "👍"}
    if r >= 5.5:
        return {"label": "Average", "color": "#FF9800", "emoji": "😐"}
    if r >= 4.0:
        return {"label": "Below Average", "color": "#FF5722", "emoji": "👎"}
    return {"label": "Poor", "color": "#F44336", "emoji": "💀"}


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if MODEL is None:
        return jsonify({"error": "Model not loaded. Run model_train.py first."}), 503

    data = request.get_json(force=True)

    # Validate required fields
    required = [
        "genre", "budget_million", "runtime_minutes", "release_year",
        "director_tier", "cast_star_power", "num_awards_won",
        "is_sequel", "is_adaptation", "season_release", "production_co_tier",
    ]
    missing = [f for f in required if f not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        X = build_features(data)
        X_s = MODEL["scaler"].transform(X)

        pred_rf = float(MODEL["rf"].predict(X_s)[0])
        pred_gb = float(MODEL["gb"].predict(X_s)[0])
        pred    = round((pred_rf * 0.5 + pred_gb * 0.5), 1)
        pred    = max(1.0, min(10.0, pred))

        # Confidence band (±0.5 = tight, ±1.0 = wide)
        rf_preds = np.array([t.predict(X_s)[0] for t in MODEL["rf"].estimators_])
        std = float(np.std(rf_preds))
        confidence_pct = round(max(0, 100 - std * 40), 1)

        breakdown = {
            "random_forest": round(pred_rf, 2),
            "gradient_boost": round(pred_gb, 2),
            "ensemble":  round(pred, 2),
        }

        return jsonify({
            "rating":      pred,
            "confidence":  confidence_pct,
            "breakdown":   breakdown,
            "verdict":     rating_label(pred),
            "std":         round(std, 3),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/stats", methods=["GET"])
def stats():
    if MODEL is None:
        return jsonify({"error": "Model not loaded."}), 503
    return jsonify({
        "mae":             MODEL.get("mae"),
        "r2":              MODEL.get("r2"),
        "f1":              MODEL.get("f1"),
        "rf_n_estimators": MODEL["rf"].n_estimators,
        "gb_n_estimators": MODEL["gb"].n_estimators,
        "accuracy_label":  f"{round((1 - MODEL.get('mae', 0.5)) * 100, 1)}%",
    })


@app.route("/genres", methods=["GET"])
def genres():
    if MODEL is None:
        return jsonify({"error": "Model not loaded."}), 503
    return jsonify({
        "genres":         MODEL["genres"],
        "director_tiers": MODEL["director_tiers"],
        "seasons":        MODEL["seasons"],
    })


if __name__ == "__main__":
    print("\n[INFO] IMDb Rating Predictor API")
    print("[INFO] Dashboard -> http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
