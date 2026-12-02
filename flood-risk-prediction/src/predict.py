import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional

from src.config import MODELS_DIR, FEATURE_COLUMNS
from src.extractors import StaticTerrainExtractor, RainfallExtractor


class FloodPredictor:
    """End-to-end inference engine for coordinate and date-based flood risk prediction."""

    def __init__(self, model_path: Optional[Path] = None):
        if model_path is None:
            model_path = MODELS_DIR / "flood_xgboost_model.joblib"
        
        if not model_path.exists():
            raise FileNotFoundError(f"Trained model not found at {model_path}. Run train.py first.")

        artifact = joblib.load(model_path)
        self.model = artifact["model"]
        self.feature_names = artifact.get("features", FEATURE_COLUMNS)

        # Initialize cached feature extractors
        self.terrain_extractor = StaticTerrainExtractor()
        self.rainfall_extractor = RainfallExtractor()

    def predict(
        self,
        latitude: float,
        longitude: float,
        date_str: str,
        custom_rainfall_1d: Optional[float] = None,
        custom_rainfall_3d: Optional[float] = None,
        custom_rainfall_7d: Optional[float] = None,
        custom_rainfall_14d: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Predict flood risk for a specific (latitude, longitude) coordinate on a given date.
        
        Optional custom rainfall parameters allow testing hypothetical heavy rain scenarios or forecasts.
        """
        # 1. Extract static terrain features
        terrain_feats = self.terrain_extractor.extract_point(latitude, longitude)

        # 2. Extract dynamic weather features
        rain_feats = self.rainfall_extractor.extract_point_date(latitude, longitude, date_str)

        # Override with custom/forecast rainfall if provided
        if custom_rainfall_1d is not None:
            rain_feats["rainfall_1d"] = float(custom_rainfall_1d)
        if custom_rainfall_3d is not None:
            rain_feats["rainfall_3d_sum"] = float(custom_rainfall_3d)
        elif custom_rainfall_1d is not None and rain_feats["rainfall_3d_sum"] < rain_feats["rainfall_1d"]:
            rain_feats["rainfall_3d_sum"] = rain_feats["rainfall_1d"] * 1.5

        if custom_rainfall_7d is not None:
            rain_feats["rainfall_7d_sum"] = float(custom_rainfall_7d)
        elif custom_rainfall_3d is not None and rain_feats["rainfall_7d_sum"] < rain_feats["rainfall_3d_sum"]:
            rain_feats["rainfall_7d_sum"] = rain_feats["rainfall_3d_sum"] * 1.8

        if custom_rainfall_14d is not None:
            rain_feats["rainfall_14d_sum"] = float(custom_rainfall_14d)
        elif custom_rainfall_7d is not None and rain_feats["rainfall_14d_sum"] < rain_feats["rainfall_7d_sum"]:
            rain_feats["rainfall_14d_sum"] = rain_feats["rainfall_7d_sum"] * 1.5

        if custom_rainfall_1d is not None or custom_rainfall_7d is not None:
            # Update API dynamically based on new rainfall
            rain_feats["api"] = float(rain_feats["rainfall_1d"] + 0.88 * (rain_feats["rainfall_7d_sum"] * 0.5))

        # 3. Assemble feature vector in exact training order
        feature_dict = {**terrain_feats, **rain_feats}
        X_df = pd.DataFrame([[feature_dict[col] for col in self.feature_names]], columns=self.feature_names)

        # 4. Predict probability
        prob = float(self.model.predict_proba(X_df)[0, 1])

        # 5. Risk category determination (3 tiers: LOW, MEDIUM, HIGH)
        if prob < 0.35:
            risk_level = "LOW"
            alert_color = "Green"
        elif prob < 0.65:
            risk_level = "MEDIUM"
            alert_color = "Yellow"
        else:
            risk_level = "HIGH"
            alert_color = "Red"

        return {
            "coordinate": {"latitude": latitude, "longitude": longitude},
            "date": date_str,
            "flood_probability": round(prob, 4),
            "risk_percentage": f"{round(prob * 100, 1)}%",
            "risk_level": risk_level,
            "alert_color": alert_color,
            "features_extracted": {k: round(v, 4) for k, v in feature_dict.items()},
        }

    def close(self):
        self.terrain_extractor.close()
        self.rainfall_extractor.close()


if __name__ == "__main__":
    # Quick sanity check prediction for a known flood-prone coordinate (e.g. Guwahati / Brahmaputra basin)
    predictor = FloodPredictor()
    result = predictor.predict(latitude=26.1445, longitude=91.7362, date_str="2024-07-05")
    
    print("\n--- FLOOD RISK INFERENCE TEST ---")
    print(f"Location: ({result['coordinate']['latitude']}, {result['coordinate']['longitude']}) on {result['date']}")
    print(f"Flood Risk Level: {result['risk_level']} ({result['risk_percentage']}) - Alert: {result['alert_color']}")
    print("Features Extracted:")
    for k, v in result["features_extracted"].items():
        print(f"  {k:<20}: {v}")
    predictor.close()
