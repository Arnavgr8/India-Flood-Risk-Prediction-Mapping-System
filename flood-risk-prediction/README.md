# India Flood-Risk MVP

This is a standalone, one-day Flask prototype. It is separate from the parent
Next.js application and does not draw a map. The frontend will render the
returned grid-cell predictions.

## Simple layout

```text
flood-risk-prediction/
├── data/raw/        # real source files, never committed
├── data/processed/  # generated tables
├── prepare_data.py
├── train.py
├── predict.py
├── app.py
├── model.pkl        # generated only after real training
├── requirements.txt
└── README.md
```

## Verified local datasets

The current flood inventory is `data/raw/floods/India_Flood_Inventory_v3.csv`:

- 6,876 events, dated 1967-01-02 through 2023-09-12
- 4,126 events fall in 2005-2024; the usable period is limited by the data
- latitude and longitude are missing for every row
- district information exists on 6,816 rows, with state information available
- relevant fields are `Start Date`, `End Date`, `Districts`, and `State`

The current rainfall file is `data/raw/rainfall/RF25_ind2023_rfp25.nc`:

- NetCDF variables: `LATITUDE`, `LONGITUDE`, `TIME`, `RAINFALL`
- daily rainfall in millimetres for 2023-01-01 through 2023-12-31
- 0.25 degree grid, approximately 6.5-38.5N and 66.5-100E
- rainfall shape is 365 x 129 x 135; coordinate reference is geographic
- latitude/longitude in degrees

The district boundary files are under `data/raw/Boundary data/India-map/`.
Use `IND_adm2.shp`; it contains district polygons and `NAME_1`/`NAME_2`
attributes. Run `py -3 train.py` to inspect the source files.

## Prepare the processed table

Run this before training:

```powershell
py -3 prepare_data.py
```

It spatially assigns each IMD rainfall grid point to an ADM2 district, matches
district names and event dates from the flood inventory, and writes
`data/processed/training.csv`. It does not create `forecast_rainfall` because
the available file contains observed rainfall, not historical forecasts.

Inspect the generated CSV before training. The script combines all available
historical rainfall files except 2024, which is reserved as the test/prediction
year.

## Model contract

The only model features are:

```text
latitude, longitude, rainfall_24h
```

The target is `flooded`, where `0` means no flood and `1` means flood. The
baseline is XGBoost. `predict.py` returns one selected date per cell with
probability and configurable `LOW`, `MEDIUM`, or `HIGH` risk.

## Current training limitation

The inventory has no event coordinates, so labels are assigned through the ADM2
district boundaries rather than direct point matching. `prepare_data.py` now
performs that mapping. An event marks matching district grid cells as flooded
during its event dates; cells without an event are candidate negative examples.

The current processed table uses 2019-2023 observed daily rainfall. The first
model intentionally uses three features. Future live forecasts can
be passed through the same `rainfall_24h` input one day at a time; do not call
historical observed rainfall a forecast in evaluation reports.

## Run the API

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
py -3 -m pip install -r requirements.txt
py -3 app.py
```

`GET /health` is available immediately. `POST /predict` accepts a location,
selected `date`, cells containing `latitude` and `longitude`, and one
`rainfall_24h` value. It returns `501` until `model.pkl` exists; it never
creates fake predictions.

## CLI prediction

Run the interactive predictor:

```powershell
py -3 cli.py
```

Enter the coordinate and selected date. The CLI automatically loads the
matching year's IMD NetCDF, selects the nearest 0.25-degree grid cell, reads
that date's rainfall, and prints one probability and `LOW`, `MEDIUM`, or
`HIGH` risk result.
