import logging
import random
import numpy as np
import pandas as pd
import geopandas as gpd
from pathlib import Path
from tqdm import tqdm
from datetime import timedelta

from src.config import (
    FLOOD_INVENTORY_PATH,
    DISTRICTS_SHP_PATH,
    PROCESSED_DATA_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TRAIN_YEARS,
    TEST_YEARS,
    INDIA_BOUNDS,
)
from src.extractors import StaticTerrainExtractor, RainfallExtractor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def load_district_lookup(shp_path: Path) -> dict:
    """Load district centroids and bounding polygons from shapefile."""
    logging.info(f"Loading district boundaries from {shp_path}...")
    gdf = gpd.read_file(shp_path)
    lookup = {}
    for _, row in gdf.iterrows():
        name_clean = str(row["NAME_2"]).lower().strip()
        state_clean = str(row["NAME_1"]).lower().strip()
        centroid = row["geometry"].centroid
        lookup[name_clean] = {
            "lat": centroid.y,
            "lon": centroid.x,
            "state": state_clean,
            "geometry": row["geometry"],
        }
    return lookup


def generate_positive_samples(df_flood: pd.DataFrame, district_lookup: dict) -> pd.DataFrame:
    """Generate positive (is_flood=1) coordinate-date samples from flood inventory."""
    logging.info("Generating positive flood samples...")
    positive_records = []

    for _, row in df_flood.iterrows():
        start_date = row["Start_dt"]
        end_date = row["End_dt"]
        if pd.isna(start_date):
            continue
        if pd.isna(end_date) or end_date < start_date:
            end_date = start_date

        districts_raw = str(row.get("Districts", ""))
        if not districts_raw or districts_raw.lower() == "nan":
            continue

        district_names = [d.strip().lower() for d in districts_raw.split(",")]

        # For multi-day floods, sample start date and middle/peak dates
        date_range = pd.date_range(start_date, end_date, freq="2D")
        if len(date_range) == 0:
            date_range = [start_date]

        for d_name in district_names:
            if d_name in district_lookup:
                d_info = district_lookup[d_name]
                base_lat = d_info["lat"]
                base_lon = d_info["lon"]

                for dt in date_range:
                    # Add slight jitter to sample multiple points within the district
                    jitter_lat = base_lat + np.random.uniform(-0.08, 0.08)
                    jitter_lon = base_lon + np.random.uniform(-0.08, 0.08)

                    positive_records.append({
                        "latitude": round(jitter_lat, 4),
                        "longitude": round(jitter_lon, 4),
                        "date": dt.strftime("%Y-%m-%d"),
                        "year": dt.year,
                        "district": d_name,
                        "is_flood": 1,
                    })

    pos_df = pd.DataFrame(positive_records).drop_duplicates(subset=["latitude", "longitude", "date"])
    logging.info(f"Generated {len(pos_df)} positive sample records.")
    return pos_df


def generate_negative_samples(pos_df: pd.DataFrame, district_lookup: dict, ratio: float = 1.5) -> pd.DataFrame:
    """Generate representative negative (is_flood=0) non-flood samples."""
    logging.info("Generating negative non-flood samples...")
    n_neg = int(len(pos_df) * ratio)
    dist_keys = list(district_lookup.keys())

    # Build lookup of (district, date) with active floods to avoid collision
    active_flood_set = set(zip(pos_df["district"], pos_df["date"]))

    neg_records = []
    all_years = list(range(2008, 2025))

    for _ in range(n_neg * 2):
        if len(neg_records) >= n_neg:
            break

        # Pick random year, random day of year (weighted across monsoon and dry seasons)
        year = random.choice(all_years)
        month = random.choices(
            population=list(range(1, 13)),
            weights=[5, 5, 6, 8, 10, 15, 18, 18, 15, 8, 5, 4],  # slight bias to monsoon to teach hard negatives
            k=1,
        )[0]
        day = random.randint(1, 28)
        dt = pd.to_datetime(f"{year:04d}-{month:02d}-{day:02d}")
        date_str = dt.strftime("%Y-%m-%d")

        d_name = random.choice(dist_keys)
        if (d_name, date_str) in active_flood_set:
            continue

        d_info = district_lookup[d_name]
        jitter_lat = d_info["lat"] + np.random.uniform(-0.1, 0.1)
        jitter_lon = d_info["lon"] + np.random.uniform(-0.1, 0.1)

        # Validate bounds
        if not (INDIA_BOUNDS["min_lat"] <= jitter_lat <= INDIA_BOUNDS["max_lat"] and
                INDIA_BOUNDS["min_lon"] <= jitter_lon <= INDIA_BOUNDS["max_lon"]):
            continue

        neg_records.append({
            "latitude": round(jitter_lat, 4),
            "longitude": round(jitter_lon, 4),
            "date": date_str,
            "year": year,
            "district": d_name,
            "is_flood": 0,
        })

    neg_df = pd.DataFrame(neg_records).drop_duplicates(subset=["latitude", "longitude", "date"])
    logging.info(f"Generated {len(neg_df)} negative sample records.")
    return neg_df


def build_full_dataset():
    """Main pipeline to build training and testing datasets."""
    district_lookup = load_district_lookup(DISTRICTS_SHP_PATH)

    # Load and clean flood inventory
    logging.info(f"Loading flood inventory from {FLOOD_INVENTORY_PATH}...")
    df_flood = pd.read_csv(FLOOD_INVENTORY_PATH)
    df_flood["Start_dt"] = pd.to_datetime(df_flood["Start Date"], errors="coerce", dayfirst=True)
    df_flood["End_dt"] = pd.to_datetime(df_flood["End Date"], errors="coerce", dayfirst=True)
    df_flood = df_flood[df_flood["Start_dt"].dt.year >= 2008].copy()

    # Generate samples
    pos_df = generate_positive_samples(df_flood, district_lookup)
    if len(pos_df) > 15000:
        pos_df = pos_df.sample(n=15000, random_state=42).reset_index(drop=True)
    neg_df = generate_negative_samples(pos_df, district_lookup, ratio=1.5)
    samples_df = pd.concat([pos_df, neg_df], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)

    logging.info(f"Total raw samples to enrich: {len(samples_df)} (Pos: {len(pos_df)}, Neg: {len(neg_df)})")

    # Initialize extractors
    terrain_extractor = StaticTerrainExtractor()
    rainfall_extractor = RainfallExtractor()

    # Extract Static Terrain Features in batch
    logging.info("Extracting terrain features (DEM, Slope, Flow Acc, TWI, Rivers)...")
    terrain_df = terrain_extractor.extract_batch(samples_df["latitude"].values, samples_df["longitude"].values)

    # Merge terrain features
    samples_df = pd.concat([samples_df, terrain_df], axis=1)

    # Extract Dynamic Rainfall Features
    logging.info("Extracting dynamic rainfall and API features from NetCDFs...")
    rain_df = rainfall_extractor.extract_batch(samples_df)
    final_df = pd.concat([samples_df, rain_df], axis=1)

    # Clean up extractor file handles
    terrain_extractor.close()
    rainfall_extractor.close()

    # Filter out noisy positive records that had zero rain / dry weather
    # (caused by multi-week nationwide inventory dates where specific district had no rain)
    valid_positives = (final_df["is_flood"] == 1) & (
        (final_df["rainfall_7d_sum"] >= 15.0) | (final_df["rainfall_1d"] >= 10.0) | (final_df["api"] >= 12.0)
    )
    valid_negatives = final_df["is_flood"] == 0

    clean_df = final_df[valid_positives | valid_negatives].copy()
    logging.info(f"Cleaned dataset shape: {clean_df.shape} (Pos: {valid_positives.sum()}, Neg: {valid_negatives.sum()})")

    # Split into Train (2008-2023) and Test (2024)
    train_df = clean_df[clean_df["year"].isin(TRAIN_YEARS)].copy()
    test_df = clean_df[clean_df["year"].isin(TEST_YEARS)].copy()

    # Save to Parquet
    train_path = PROCESSED_DATA_DIR / "train_2008_2023.parquet"
    test_path = PROCESSED_DATA_DIR / "test_2024.parquet"

    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)

    logging.info(f"Train dataset (2008-2023) saved to {train_path} | Shape: {train_df.shape}")
    logging.info(f"Test dataset (2024) saved to {test_path} | Shape: {test_df.shape}")

    # Summary
    print("\nDataset Build Complete:")
    print(f"Train samples (2008-2023): {len(train_df)} | Flood rate: {train_df['is_flood'].mean():.2%}")
    print(f"Test samples (2024):      {len(test_df)} | Flood rate: {test_df['is_flood'].mean():.2%}")
    print("\nFeature Summary:")
    print(train_df[FEATURE_COLUMNS].describe().T[["mean", "std", "min", "max"]])


if __name__ == "__main__":
    build_full_dataset()
