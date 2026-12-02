import math
import numpy as np
import pandas as pd
import rasterio
import geopandas as gpd
from shapely.geometry import Point
from shapely.strtree import STRtree
import xarray as xr
from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional

from src.config import (
    DEM_PATH,
    ACC_PATH,
    RIVERS_SHP_PATH,
    RAINFALL_DIR,
    INDIA_BOUNDS,
    API_DECAY_FACTOR,
)


class StaticTerrainExtractor:
    """Extracts static terrain and hydrological proximity features for coordinates."""

    def __init__(self):
        self._dem_src = rasterio.open(DEM_PATH)
        self._acc_src = rasterio.open(ACC_PATH)
        self._dem_nodata = self._dem_src.nodata or 32767
        self._acc_nodata = self._acc_src.nodata or 4294967295

        # Preload and index rivers in India bounding box
        india_bbox = (
            INDIA_BOUNDS["min_lon"],
            INDIA_BOUNDS["min_lat"],
            INDIA_BOUNDS["max_lon"],
            INDIA_BOUNDS["max_lat"],
        )
        rivers_gdf = gpd.read_file(RIVERS_SHP_PATH, bbox=india_bbox)
        self._river_geoms = rivers_gdf.geometry.values
        self._river_discharges = rivers_gdf["DIS_AV_CMS"].fillna(0.0).values
        self._river_tree = STRtree(self._river_geoms)

    def extract_point(self, lat: float, lon: float) -> Dict[str, float]:
        """Extract terrain features for a single (lat, lon) point."""
        batch_df = self.extract_batch([lat], [lon])
        return batch_df.iloc[0].to_dict()

    def extract_batch(self, lats: Union[List[float], np.ndarray], lons: Union[List[float], np.ndarray]) -> pd.DataFrame:
        """Extract terrain features vectorized for a batch of coordinates."""
        lats = np.asarray(lats, dtype=float)
        lons = np.asarray(lons, dtype=float)
        n = len(lats)

        coords = list(zip(lons, lats))

        # Sample Elevation
        dem_samples = np.array([val[0] for val in self._dem_src.sample(coords)], dtype=float)
        dem_samples[dem_samples == self._dem_nodata] = np.nan
        # Replace invalid or below sea level values reasonably
        dem_samples = np.clip(np.nan_to_num(dem_samples, nan=10.0), a_min=0.0, a_max=8848.0)

        # Sample Flow Accumulation
        acc_samples = np.array([val[0] for val in self._acc_src.sample(coords)], dtype=float)
        acc_samples[acc_samples == self._acc_nodata] = 1.0
        acc_samples = np.clip(np.nan_to_num(acc_samples, nan=1.0), a_min=1.0, a_max=1e8)

        # Calculate local slope using raster neighborhood
        slopes = np.zeros(n, dtype=float)
        cell_size_deg = self._dem_src.res[0]  # approx 15 arc-seconds ~ 0.004166 deg (~450m)
        cell_size_m = cell_size_deg * 111320.0

        for i, (x, y) in enumerate(coords):
            try:
                row, col = self._dem_src.index(x, y)
                window = rasterio.windows.Window(col - 1, row - 1, 3, 3)
                arr = self._dem_src.read(1, window=window, boundless=True, fill_value=dem_samples[i]).astype(np.float32)
                if arr.shape == (3, 3):
                    dz_dx = ((arr[0, 2] + 2.0 * arr[1, 2] + arr[2, 2]) - (arr[0, 0] + 2.0 * arr[1, 0] + arr[2, 0])) / (8.0 * cell_size_m)
                    dz_dy = ((arr[2, 0] + 2.0 * arr[2, 1] + arr[2, 2]) - (arr[0, 0] + 2.0 * arr[0, 1] + arr[0, 2])) / (8.0 * cell_size_m)
                    rise = math.sqrt(dz_dx**2 + dz_dy**2)
                    slopes[i] = math.degrees(math.atan(rise))
                else:
                    slopes[i] = 1.0
            except Exception:
                slopes[i] = 1.0

        slopes = np.clip(slopes, a_min=0.01, a_max=85.0)

        # Topographic Wetness Index (TWI): ln(a / tan(beta))
        tan_slopes = np.tan(np.radians(slopes)) + 0.001
        twi = np.log((acc_samples * cell_size_m) / tan_slopes)
        twi = np.clip(np.nan_to_num(twi, nan=5.0), a_min=0.0, a_max=30.0)

        # Distance to Nearest River & Nearest River Discharge
        pts = [Point(x, y) for x, y in zip(lons, lats)]
        nearest_indices = self._river_tree.nearest(pts)
        
        # Approximate degrees to kilometers conversion (1 deg ~ 111.139 km)
        dist_km = np.zeros(n, dtype=float)
        river_discharge = np.zeros(n, dtype=float)

        for i, (pt, idx) in enumerate(zip(pts, nearest_indices)):
            nearest_geom = self._river_geoms[idx]
            deg_dist = pt.distance(nearest_geom)
            dist_km[i] = deg_dist * 111.139
            river_discharge[i] = self._river_discharges[idx]

        return pd.DataFrame({
            "elevation": dem_samples,
            "slope": slopes,
            "flow_accumulation": np.log10(acc_samples + 1.0),
            "twi": twi,
            "dist_to_river_km": dist_km,
            "river_discharge": np.log1p(np.maximum(river_discharge, 0.0)),
        })

    def close(self):
        if self._dem_src:
            self._dem_src.close()
        if self._acc_src:
            self._acc_src.close()


class RainfallExtractor:
    """Extracts dynamic rainfall and Antecedent Precipitation Index (API) from NetCDFs."""

    def __init__(self, rainfall_dir: Path = RAINFALL_DIR):
        self.rainfall_dir = Path(rainfall_dir)
        self._datasets: Dict[int, xr.Dataset] = {}
        self._rainfall_arrays: Dict[int, np.ndarray] = {}
        self._times: Dict[int, pd.DatetimeIndex] = {}

        # Discover all available rainfall netCDF files
        available_files = list(self.rainfall_dir.glob("RF25_ind*_rfp25.nc"))
        self.available_years = sorted([
            int(p.stem.replace("RF25_ind", "").replace("_rfp25", ""))
            for p in available_files
            if p.stem.replace("RF25_ind", "").replace("_rfp25", "").isdigit()
        ])

    def _resolve_year(self, year: int) -> int:
        """Clamp year to available IMD rainfall datasets (e.g. 2008-2024)."""
        if not self.available_years:
            return year
        if year in self.available_years:
            return year
        if year > self.available_years[-1]:
            return self.available_years[-1]
        return self.available_years[0]

    def load_year(self, year: int):
        return self._load_year(year)

    def _load_year(self, year: int):
        resolved_year = self._resolve_year(year)
        if resolved_year in self._datasets:
            return
        file_path = self.rainfall_dir / f"RF25_ind{resolved_year}_rfp25.nc"
        if not file_path.exists():
            raise FileNotFoundError(f"Rainfall file not found for year {resolved_year}: {file_path}")
        
        ds = xr.open_dataset(file_path)
        self._datasets[resolved_year] = ds
        # Pre-load rainfall array into numpy for rapid indexing (Shape: [TIME, LATITUDE, LONGITUDE])
        self._rainfall_arrays[resolved_year] = np.nan_to_num(ds["RAINFALL"].values, nan=0.0)
        self._times[resolved_year] = pd.to_datetime(ds["TIME"].values).normalize()
        self._lats = ds["LATITUDE"].values
        self._lons = ds["LONGITUDE"].values

    def extract_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorized rainfall extraction across years."""
        weights = np.array([API_DECAY_FACTOR ** i for i in range(14)][::-1])
        results = [None] * len(df)
        
        # Group indices by year
        df_work = df.copy()
        df_work["_orig_idx"] = np.arange(len(df))
        df_work["_dt"] = pd.to_datetime(df_work["date"]).dt.normalize()
        
        for year, group in df_work.groupby("year"):
            resolved_year = self._resolve_year(int(year))
            self._load_year(resolved_year)
            times = self._times[resolved_year]
            arr = self._rainfall_arrays[resolved_year]
            
            # Map latitudes and longitudes to indices
            lat_indices = np.clip(np.round((group["latitude"].values - 6.5) / 0.25).astype(int), 0, len(self._lats) - 1)
            lon_indices = np.clip(np.round((group["longitude"].values - 66.5) / 0.25).astype(int), 0, len(self._lons) - 1)
            
            # Day indices in year
            dts = group["_dt"].values
            day_indices = np.searchsorted(times.values, dts)
            day_indices = np.clip(day_indices, 0, len(times) - 1)
            
            orig_indices = group["_orig_idx"].values
            
            for i in range(len(group)):
                d_idx = day_indices[i]
                l_idx = lat_indices[i]
                ln_idx = lon_indices[i]
                
                start_idx = max(0, d_idx - 13)
                rain_slice = arr[start_idx : d_idx + 1, l_idx, ln_idx]
                if len(rain_slice) < 14 and resolved_year > 2008:
                    try:
                        prev_year = self._resolve_year(resolved_year - 1)
                        self._load_year(prev_year)
                        prev_needed = 14 - len(rain_slice)
                        prev_slice = self._rainfall_arrays[prev_year][-prev_needed:, l_idx, ln_idx]
                        rain_slice = np.concatenate([prev_slice, rain_slice])
                    except Exception:
                        pass
                if len(rain_slice) < 14:
                    rain_slice = np.pad(rain_slice, (14 - len(rain_slice), 0), mode="constant")
                
                results[orig_indices[i]] = {
                    "rainfall_1d": float(rain_slice[-1]),
                    "rainfall_3d_sum": float(np.sum(rain_slice[-3:])),
                    "rainfall_7d_sum": float(np.sum(rain_slice[-7:])),
                    "rainfall_14d_sum": float(np.sum(rain_slice)),
                    "api": float(np.sum(rain_slice * weights)),
                }
        return pd.DataFrame(results)

    def extract_point_date(self, lat: float, lon: float, date_str: str) -> Dict[str, float]:
        """Extract rainfall features for a specific coordinate and date."""
        target_date = pd.to_datetime(date_str)
        year = target_date.year
        resolved_year = self._resolve_year(year)
        self._load_year(resolved_year)

        # Coordinate to Grid Index
        lat_idx = int(np.clip(np.argmin(np.abs(self._lats - lat)), 0, len(self._lats) - 1))
        lon_idx = int(np.clip(np.argmin(np.abs(self._lons - lon)), 0, len(self._lons) - 1))

        # Remap target_date to resolved year for day-matching if year was clamped
        if year != resolved_year:
            try:
                target_date = target_date.replace(year=resolved_year)
            except ValueError:
                # e.g. Feb 29 leap day fallback
                target_date = target_date.replace(year=resolved_year, day=28)

        # Find day index in year
        times = self._times[resolved_year]
        day_indices = np.where(times.normalize() == target_date.normalize())[0]
        if len(day_indices) == 0:
            # Fallback to nearest date in year
            day_idx = int(np.argmin(np.abs(times - target_date)))
        else:
            day_idx = int(day_indices[0])

        # Get slice of previous 14 days
        start_idx = max(0, day_idx - 13)
        rain_slice = self._rainfall_arrays[resolved_year][start_idx : day_idx + 1, lat_idx, lon_idx]
        rain_slice = np.nan_to_num(rain_slice, nan=0.0)

        # If near start of year and need previous days, load previous year
        if len(rain_slice) < 14 and resolved_year > 2008:
            try:
                prev_year = self._resolve_year(resolved_year - 1)
                self._load_year(prev_year)
                prev_needed = 14 - len(rain_slice)
                prev_slice = self._rainfall_arrays[prev_year][-prev_needed:, lat_idx, lon_idx]
                prev_slice = np.nan_to_num(prev_slice, nan=0.0)
                rain_slice = np.concatenate([prev_slice, rain_slice])
            except Exception:
                pass
                self._load_year(year - 1)
                prev_needed = 14 - len(rain_slice)
                prev_slice = self._rainfall_arrays[year - 1][-prev_needed:, lat_idx, lon_idx]
                prev_slice = np.nan_to_num(prev_slice, nan=0.0)
                rain_slice = np.concatenate([prev_slice, rain_slice])
            except Exception:
                pass

        # Pad with zeros if still less than 14 days
        if len(rain_slice) < 14:
            rain_slice = np.pad(rain_slice, (14 - len(rain_slice), 0), mode="constant")

        # 1-day rain is the last element
        rain_1d = float(rain_slice[-1])
        rain_3d = float(np.sum(rain_slice[-3:]))
        rain_7d = float(np.sum(rain_slice[-7:]))
        rain_14d = float(np.sum(rain_slice))

        # Calculate Antecedent Precipitation Index (API): API_t = sum(Rain_{t-i} * decay^i)
        weights = np.array([API_DECAY_FACTOR ** i for i in range(14)][::-1])
        api = float(np.sum(rain_slice * weights))

        return {
            "rainfall_1d": rain_1d,
            "rainfall_3d_sum": rain_3d,
            "rainfall_7d_sum": rain_7d,
            "rainfall_14d_sum": rain_14d,
            "api": api,
        }

    def close(self):
        for ds in self._datasets.values():
            ds.close()
