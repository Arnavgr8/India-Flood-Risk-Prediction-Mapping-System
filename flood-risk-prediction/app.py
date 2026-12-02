"""Flask API for flood-risk predictions using the FloodPredictor inference engine."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure flood-risk-prediction is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, jsonify, request
from flask_cors import CORS
from src.predict import FloodPredictor

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# Global predictor instance
predictor: FloodPredictor | None = None


def get_predictor() -> FloodPredictor:
    global predictor
    if predictor is None:
        predictor = FloodPredictor()
    return predictor


@app.after_request
def add_cors_headers(response):
    """Ensure CORS headers for cross-origin API calls."""
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.get("/health")
def health() -> tuple[object, int]:
    """Report that the API process and model are available."""
    try:
        p = get_predictor()
        return jsonify({
            "status": "ok",
            "model_loaded": p.model is not None,
            "features": p.feature_names,
        }), 200
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


@app.post("/predict")
def predict() -> tuple[object, int]:
    """
    Return flood risk predictions for single or multiple points/areas.

    Accepts:
    1. Single point:
       {"latitude": 26.14, "longitude": 91.73, "date": "2024-07-05", "custom_rainfall_1d": 20.0}
    2. Areas list:
       {"areas": [{"id": "1", "name": "Guwahati", "latitude": 26.14, "longitude": 91.73, "date": "2024-07-05"}]}
    3. Cells format:
       {"cells": [{"latitude": 26.14, "longitude": 91.73}], "date": "2024-07-05"}
    """
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "JSON object required in request body"}), 400

    try:
        engine = get_predictor()

        # Format 1: Areas list
        if "areas" in payload and isinstance(payload["areas"], list):
            results = []
            for item in payload["areas"]:
                lat = float(item.get("latitude") if item.get("latitude") is not None else item.get("center", {}).get("lat"))
                lon = float(item.get("longitude") if item.get("longitude") is not None else item.get("center", {}).get("lng"))
                date_str = str(item.get("date", "2024-07-05"))
                custom_rain = item.get("custom_rainfall_1d")

                prediction = engine.predict(
                    latitude=lat,
                    longitude=lon,
                    date_str=date_str,
                    custom_rainfall_1d=float(custom_rain) if custom_rain is not None else None,
                )
                results.append({
                    "id": item.get("id"),
                    "name": item.get("name"),
                    **prediction,
                })
            return jsonify({"results": results}), 200

        # Format 2: Cells format
        elif "cells" in payload and isinstance(payload["cells"], list):
            date_str = str(payload.get("date", "2024-07-05"))
            results = []
            for cell in payload["cells"]:
                lat = float(cell["latitude"])
                lon = float(cell["longitude"])
                prediction = engine.predict(latitude=lat, longitude=lon, date_str=date_str)
                results.append(prediction)
            return jsonify({
                "location": payload.get("location", "selected-area"),
                "date": date_str,
                "predictions": results,
            }), 200

        # Format 3: Single point
        elif "latitude" in payload and "longitude" in payload:
            lat = float(payload["latitude"])
            lon = float(payload["longitude"])
            date_str = str(payload.get("date", "2024-07-05"))
            custom_rain = payload.get("custom_rainfall_1d")

            prediction = engine.predict(
                latitude=lat,
                longitude=lon,
                date_str=date_str,
                custom_rainfall_1d=float(custom_rain) if custom_rain is not None else None,
            )
            return jsonify(prediction), 200

        else:
            return jsonify({
                "error": "Request must include 'areas' array, 'cells' array, or 'latitude' and 'longitude' coordinates."
            }), 400

    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 404
    except (KeyError, TypeError, ValueError) as error:
        return jsonify({"error": str(error)}), 400
    except Exception as error:
        return jsonify({"error": f"Internal prediction error: {str(error)}"}), 500


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    print(f"Starting Flood Prediction API on http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
