# Flood Risk Prediction

A map-based flood-risk prediction prototype for locations in India. The Next.js frontend lets you search for places or draw areas on a Google Map. When you run a prediction, it sends each area's center coordinates and selected date to a Flask API. The Python backend extracts terrain, river, and rainfall features, runs the trained model, and returns a risk level and probability for the frontend to display.

> **Prediction scope:** Each drawn or searched area is currently predicted at its center point. The drawn circle is a map selection aid; the backend does not calculate a separate prediction for every point inside it.

## How it works

1. Search for a place or draw an area on the map.
2. Choose a date and select **Predict**.
3. The frontend sends the area's latitude, longitude, date, and optional one-day rainfall override to the Flask API.
4. The backend samples terrain and river data, looks up rainfall data, and runs the saved model.
5. The frontend shows the LOW, MEDIUM, or HIGH risk result and extracted feature values.

The prediction API is in `flood-risk-prediction/app.py`; the inference and feature extraction code is in `flood-risk-prediction/src/`.

## Requirements

- Node.js and npm
- Python 3.10 or later
- A Google Maps JavaScript API key with Maps JavaScript API and Places API (New) enabled
- The model and geospatial/rainfall data files expected under `flood-risk-prediction/`

The Python dependencies are Flask, Flask-CORS, joblib, NumPy, pandas, scikit-learn, XGBoost, rasterio, GeoPandas, Shapely, xarray, and netCDF4. Install compatible versions for your Python platform. Geospatial packages such as rasterio and GeoPandas may require platform-specific setup.

## Configure Google Maps

Copy `.env.example` to `.env.local` and set your browser-restricted API key:

```env
NEXT_PUBLIC_GOOGLE_MAPS_API_KEY=your_api_key
NEXT_PUBLIC_GOOGLE_MAPS_MAP_ID=your_map_id
NEXT_PUBLIC_GOOGLE_MAPS_BOUNDARIES_ENABLED=false
```

The map and place search require the API key. A map ID with the relevant boundary feature layers is needed to highlight selected administrative boundaries. Keep browser keys restricted to the domains used by your app.

## Run locally

From the repository root, start the Python API in one terminal:

```powershell
py -3 -m pip install flask flask-cors joblib numpy pandas scikit-learn xgboost rasterio geopandas shapely xarray netCDF4
py -3 flood-risk-prediction/app.py
```

In a second terminal, install and start the frontend:

```powershell
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). The frontend checks the backend at `http://127.0.0.1:5000/health`; the Next.js `/api/*` rewrite forwards requests to that backend. To use a different backend URL, set `NEXT_PUBLIC_API_URL` before starting Next.js.

## API overview

The backend exposes:

- `GET /health` — checks that the model and API are available.
- `POST /predict` — predicts one coordinate or a list of areas.

Example request:

```json
{
  "areas": [
    {
      "id": "area-1",
      "name": "Guwahati",
      "latitude": 26.1445,
      "longitude": 91.7362,
      "date": "2024-07-05",
      "custom_rainfall_1d": null
    }
  ]
}
```

Each result includes a `risk_level`, `risk_percentage`, `flood_probability`, and `features_extracted` object. The frontend uses the returned `id` to attach each prediction to the right map area.

## Data and date limitations

- The backend reads the trained artifact at `flood-risk-prediction/models/flood_xgboost_model.joblib` and terrain, river, and rainfall files under `flood-risk-prediction/data/raw/`.
- Predictions require those files to be present locally. The model is not retrained when the API starts.
- Rainfall comes from the available historical IMD NetCDF files. If the selected year is outside the available range, the extractor maps it to an available year; a future date is therefore **not a live forecast**.
- The selected circle's radius is not included in the current model input. Risk describes the center coordinate and date.
- The model reports LOW below 35% probability, MEDIUM from 35% to below 65%, and HIGH at 65% or above.

## Project structure

```text
app/                         Next.js map and frontend
flood-risk-prediction/
  app.py                     Flask prediction API
  src/predict.py             Model inference pipeline
  src/extractors.py          Terrain, river, and rainfall features
  models/                    Saved trained model
  data/raw/                  Source geospatial and rainfall data
```
