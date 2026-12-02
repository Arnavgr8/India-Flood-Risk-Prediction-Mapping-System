"""Interactive command-line flood-risk prediction."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

# Ensure flood-risk-prediction is on sys.path
PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.predict import FloodPredictor


def main() -> None:
    """Read coordinate and date, run FloodPredictor inference engine, and print results."""
    try:
        latitude = float(input("Latitude: ").strip())
        longitude = float(input("Longitude: ").strip())
        selected_date = input("Date (YYYY-MM-DD): ").strip()

        predictor = FloodPredictor()
        result = predictor.predict(latitude=latitude, longitude=longitude, date_str=selected_date)
        print("\nPrediction Result:")
        print(json.dumps(result, indent=2))
        predictor.close()
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
