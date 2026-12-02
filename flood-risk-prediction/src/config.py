from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# Ensure target directories exist
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Raw Data Paths
DEM_PATH = RAW_DATA_DIR / "hyd_as_dem_15s" / "hyd_as_dem_15s.tif"
ACC_PATH = RAW_DATA_DIR / "hyd_as_acc_15s" / "hyd_as_acc_15s.tif"
RIVERS_SHP_PATH = RAW_DATA_DIR / "HydroRIVERS" / "HydroRIVERS_v10_as_shp" / "HydroRIVERS_v10_as.shp"
FLOOD_INVENTORY_PATH = RAW_DATA_DIR / "floods" / "India_Flood_Inventory_v3.csv"
DISTRICTS_SHP_PATH = RAW_DATA_DIR / "Boundary data" / "India-map" / "IND_adm2.shp"
RAINFALL_DIR = RAW_DATA_DIR / "rainfall"
SOIL_MOISTURE_TRAIN_PATH = RAW_DATA_DIR / "soil_moisture" / "soil_layers_training_dataset.csv"
SOIL_MOISTURE_2024_PATH = RAW_DATA_DIR / "soil_moisture" / "era5_land_soil_moisture_2024.csv"

# Geographic Bounds for India
INDIA_BOUNDS = {
    "min_lat": 6.5,
    "max_lat": 37.5,
    "min_lon": 68.0,
    "max_lon": 97.5,
}

# API & Rolling Rainfall Config
API_DECAY_FACTOR = 0.88  # Typical daily antecedent precipitation decay
RAINFALL_LAGS = [1, 3, 7, 14]

# Model Feature Definitions
FEATURE_COLUMNS = [
    "elevation",
    "slope",
    "flow_accumulation",
    "twi",
    "dist_to_river_km",
    "river_discharge",
    "rainfall_1d",
    "rainfall_3d_sum",
    "rainfall_7d_sum",
    "rainfall_14d_sum",
    "api",
]

TARGET_COLUMN = "is_flood"

# Dataset Splitting
TRAIN_YEARS = list(range(2008, 2024))  # 2008 to 2023 inclusive
TEST_YEARS = [2024]
