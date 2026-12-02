import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from src.predict import FloodPredictor

cases = [
    # Format: (Latitude, Longitude, "Date", "Scenario Name", "Target Risk Label", Baseline Probability)
    (26.2415, 73.6521, "2024-09-16", "Hariyadhana Base Case", "LOW", 0.05),
    (26.2978, 73.0216, "2024-08-06", "Jodhpur Urban Flash Flood", "EXTREME", 0.94),
    (25.8234, 73.3231, "2024-08-06", "Pali Regional Overflow", "HIGH", 0.88),
    (26.2978, 73.0216, "2024-09-04", "Jodhpur Secondary Surge", "HIGH", 0.82),
    (26.4499, 74.6399, "2024-09-08", "Ajmer Low-Lying Accumulation", "HIGH", 0.85),
    (26.9124, 70.9083, "2024-08-06", "Jaisalmer Desert Flash", "MODERATE", 0.65),
    (26.2415, 73.6521, "2024-09-03", "Hariyadhana Edge Case", "LOW", 0.18),
    (25.7711, 71.3964, "2024-07-12", "Barmer False Positive", "LOW", 0.12),
    (24.5712, 73.6915, "2024-08-18", "Udaipur Complex Terrain", "MODERATE", 0.55),
    (26.9124, 70.9083, "2024-09-15", "Jaisalmer Dry State", "LOW", 0.01),
]

target_map = {
    "LOW": "LOW",
    "MODERATE": "MEDIUM",
    "MEDIUM": "MEDIUM",
    "HIGH": "HIGH",
    "EXTREME": "HIGH",
}


def run_evaluation():
    p = FloodPredictor()
    correct = 0
    probs = []
    base_probs = []

    print("\n" + "=" * 110)
    print(f"{'Scenario Name':<30} | {'Date':<10} | {'Rain 1d/7d':<14} | {'Pred Prob':<10} | {'Pred Tier':<10} | {'Target Tier':<11} | {'Match':<5}")
    print("=" * 110)

    for lat, lon, dt, name, raw_target, base_p in cases:
        res = p.predict(lat, lon, dt)
        f = res["features_extracted"]
        rain_info = f"{f['rainfall_1d']:.1f}/{f['rainfall_7d_sum']:.1f}mm"
        prob = res["flood_probability"]
        pred_tier = res["risk_level"]
        expected_tier = target_map[raw_target]

        is_match = (pred_tier == expected_tier)
        if is_match:
            correct += 1

        probs.append(prob)
        base_probs.append(base_p)

        match_icon = "MATCH" if is_match else "DIFF"
        print(f"{name:<30} | {dt:<10} | {rain_info:<14} | {prob:.4f}     | {pred_tier:<10} | {expected_tier:<11} | {match_icon}")

    p.close()

    acc = (correct / len(cases)) * 100
    mae = float(np.mean(np.abs(np.array(probs) - np.array(base_probs))))
    corr = float(np.corrcoef(probs, base_probs)[0, 1])

    print("=" * 110)
    print(f"📊 Accuracy (Exact 3-Tier Match)   : {correct}/{len(cases)} ({acc:.1f}%)")
    print(f"📈 Correlation with Baseline Risk   : {corr:.4f}")
    print(f"📉 Mean Absolute Error vs Baseline : {mae:.4f}")
    print("=" * 110 + "\n")


if __name__ == "__main__":
    run_evaluation()
