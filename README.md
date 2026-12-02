# India Flood-Risk Prediction & Mapping System

An interactive flood-risk mapping application that combines geographical area selection with a data-driven flood-risk prediction pipeline. The system uses historical flood records, IMD rainfall data, and geospatial processing to support flood-risk assessment across India.

## Key Features

### Interactive Flood Mapping
- Interactive Google Maps interface for exploring geographical locations.
- Search for locations using Google Places Autocomplete.
- Select geographical areas using adjustable radius-based pins.
- Select dates and save multiple geographical areas.
- View saved locations and their associated geographical information in a tabular format.

### Flood-Risk Prediction Pipeline
- Processes historical flood-event records and daily gridded rainfall data from IMD.
- Maps rainfall grid points and historical flood events to district boundaries using geospatial processing.
- Uses geographical coordinates and 24-hour rainfall as model features.
- Uses an XGBoost baseline for flood probability estimation.
- Supports LOW, MEDIUM, and HIGH risk classifications.

## Technology Stack

**Frontend**
- Next.js 16
- React 19
- Google Maps JavaScript API
- `@vis.gl/react-google-maps`

**Backend & Machine Learning**
- Python
- Flask
- XGBoost

**Data & Geospatial Processing**
- IMD Gridded Rainfall Data (NetCDF)
- Historical India Flood Inventory
- District Boundary Shapefiles (ADM2)

## Data Sources

### Historical Flood Inventory
- 6,876 recorded flood events.
- Events dated between January 1967 and September 2023.
- Contains district and state information.

### IMD Rainfall Dataset
- Daily gridded rainfall measurements in millimetres.
- Spatial resolution of 0.25 degrees.
- Geographic coverage across India.

## Prediction Pipeline

The initial model uses three features:

- Latitude
- Longitude
- 24-hour rainfall (`rainfall_24h`)

The target variable is `flooded`, where 0 represents no flood and 1 represents a flood event.

Historical flood events are mapped to district boundaries because the inventory does not contain individual event coordinates. Corresponding rainfall grid cells are then used to prepare the training dataset.

## Application Architecture

The application consists of two main components:

1. **Next.js Frontend:** Handles map interaction, location search, geographical area selection, date selection, and saved location inputs.
2. **Flask Backend:** Handles rainfall data processing, geospatial preparation, and the flood-risk prediction workflow.

The planned prediction API accepts a selected date, geographical coordinates, and rainfall information, and returns flood-probability and risk-classification results.

## Project Structure

The project contains two application components:

- `frontend/` – Next.js mapping interface.
- `backend/` – Flask application, data preparation scripts, training pipeline, and prediction logic.

## Future Improvements

- Complete frontend-to-backend prediction integration.
- Train and evaluate the flood prediction model.
- Integrate reliable rainfall forecasts for forward-looking predictions.
- Improve geographical labelling using more precise flood-event location data.
- Expand model features and evaluate prediction performance.

---

**Project:** India Flood-Risk Prediction & Mapping System  
**Purpose:** Geospatial flood-risk assessment and interactive mapping across India.
