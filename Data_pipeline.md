# Air Pollution App — Architecture Walkthrough

## Project Structure

```
air_pollution_app/
├── app.py                     # Flask server (routes)
├── templates/index.html       # Single-page HTML UI
├── static/
│   ├── script.js              # Frontend logic (fetch, render)
│   └── style.css              # Styling
├── utils/
│   ├── gee_pipeline.py        # Google Earth Engine data pipeline
│   └── predict.py             # Model loading & inference
├── models/                    # 7 Keras models (pm2.5, pm10, no2, so2, co, o3, aod)
└── data/X_test.npy            # Cached test dataset for demo predictions
```

---

## 1. How Google Earth Engine (GEE) Works in This App

GEE is used exclusively through the **"Current Prediction"** button → `/real-predict` endpoint. The entire GEE logic lives in [gee_pipeline.py](file:///c:/Users/revan/OneDrive/Desktop/Air_Poll_New/air_pollution_app/utils/gee_pipeline.py).

### Initialization
```python
ee.Initialize()  # authenticates using local GEE credentials (~/.config/earthengine/)
```

### Region of Interest
The app fetches data for a **20 km buffer around Mumbai** (lat=19.0760, lon=72.8777):
```python
region = ee.Geometry.Point([lon, lat]).buffer(20000)
```

> [!NOTE]
> The metadata returned to the frontend says "28.7041, 77.1025" (Delhi coordinates), which is inconsistent with the actual fetch coordinates (Mumbai). This appears to be a hardcoded string that was never updated.

### What Data Is Fetched

The pipeline constructs a **24-feature vector per day** for the **last 5 days**. Features are split into two categories:

#### Static Features (9) — fetched once, reused for all 5 days

| # | Feature | GEE Dataset | Band |
|---|---------|-------------|------|
| 1 | Land Cover | `MODIS/061/MCD12Q1` | `LC_Type1` |
| 2 | Elevation | `USGS/SRTMGL1_003` | `elevation` |
| 3 | Slope | Derived from DEM | `slope` |
| 4 | Aspect | Derived from DEM | `aspect` |
| 5 | Population Density | `WorldPop/GP/100m/pop` | `population` |
| 6 | Nighttime Lights | `NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG` | `avg_rad` |
| 7 | NDVI | `MODIS/061/MOD13A2` | `NDVI` |
| 8 | Urban Fraction | `ESA/WorldCover/v100` (class==50) | `Map` |
| 9 | Industrial Areas | Hardcoded `0.0` | — |

#### Dynamic Features (15) — fetched per day via date-filtered collections

| # | Feature | GEE Dataset | Band / Derivation |
|---|---------|-------------|-------------------|
| 1 | PM2.5 | **Derived** from AOD | `AOD × 80.0` |
| 2 | PM10 | **Derived** from PM2.5 | `PM2.5 × 2.5` |
| 3 | NO₂ | `COPERNICUS/S5P/NRTI/L3_NO2` | `NO2_column_number_density` |
| 4 | SO₂ | `COPERNICUS/S5P/NRTI/L3_SO2` | `SO2_column_number_density` |
| 5 | CO | `COPERNICUS/S5P/NRTI/L3_CO` | `CO_column_number_density` |
| 6 | O₃ | `COPERNICUS/S5P/NRTI/L3_O3` | `O3_column_number_density` |
| 7 | AOD | `COPERNICUS/S5P/NRTI/L3_AER_AI` | `absorbing_aerosol_index` |
| 8 | Temperature (2m) | `NOAA/GFS025` | `temperature_2m_above_ground` |
| 9 | Relative Humidity | `NOAA/GFS025` | `relative_humidity_2m_above_ground` |
| 10 | Wind Speed | `NOAA/GFS025` | Computed: `√(u² + v²)` |
| 11 | Wind Direction | `NOAA/GFS025` | Computed: `arctan2(u,v)` |
| 12 | Surface Pressure | `NOAA/GFS025` | `surface_pressure` |
| 13 | Precipitation | `NOAA/GFS025` | `total_precipitation_surface` |
| 14 | Solar Radiation | `NOAA/GFS025` | `downward_shortwave_radiation_flux` |
| 15 | Fire Emissions | `MODIS/061/MOD14A1` | `MaxFRP` |

### How GEE API Calls Work

Each call follows this pattern:
1. **Filter** an `ImageCollection` by date range and/or region
2. **Reduce** to a single image via `.mean()`
3. **Extract** region mean via `reduceRegion(ee.Reducer.mean(), region)`
4. **Retrieve** the value via `.getInfo()` (this is the **blocking server call**)

The pipeline batches related bands into single API calls (e.g., all S5P pollutants in one `ee.Image.cat()`) to minimize round-trips.

---

## 2. Data Processing Pipeline

After raw values are fetched, the data goes through these steps in [gee_pipeline.py](file:///c:/Users/revan/OneDrive/Desktop/Air_Poll_New/air_pollution_app/utils/gee_pipeline.py#L185-L228):

```mermaid
flowchart LR
    A["Raw GEE Values<br/>(5 days × 24 features)"] --> B["Missing Value Handling<br/>-999 → 0, NaN → 0"]
    B --> C["Normalization<br/>(min-range for known cols,<br/>x/(|x|+1) for others)"]
    C --> D["Clip to [0, 1]"]
    D --> E["Reshape to<br/>(1, 5, 10, 10, 24)"]
    E --> F["Model Inference"]
```

| Step | Details |
|------|---------|
| **Missing values** | Replace `-999` and `NaN` with `0.0` |
| **Normalization** | Columns 9–15 (pollutants) use known `min`/`range` from training data. All other columns use `x / (|x| + 1)` soft normalization |
| **Clipping** | All values clipped to `[0.0, 1.0]` |
| **Reshaping** | [(5, 24)](file:///c:/Users/revan/OneDrive/Desktop/Air_Poll_New/air_pollution_app/app.py#7-11) → [(5, 1, 1, 24)](file:///c:/Users/revan/OneDrive/Desktop/Air_Poll_New/air_pollution_app/app.py#7-11) → tiled to [(5, 10, 10, 24)](file:///c:/Users/revan/OneDrive/Desktop/Air_Poll_New/air_pollution_app/app.py#7-11) → batch dim added → [(1, 5, 10, 10, 24)](file:///c:/Users/revan/OneDrive/Desktop/Air_Poll_New/air_pollution_app/app.py#7-11) |

The final shape [(1, 5, 10, 10, 24)](file:///c:/Users/revan/OneDrive/Desktop/Air_Poll_New/air_pollution_app/app.py#7-11) represents: **1 sample × 5 timesteps × 10×10 spatial grid × 24 features**.

---

## 3. How Data Preview Works

The **data preview** is the raw (pre-normalization) pollutant values shown to the user alongside predictions.

### Backend Side
In [gee_pipeline.py](file:///c:/Users/revan/OneDrive/Desktop/Air_Poll_New/air_pollution_app/utils/gee_pipeline.py#L101-L139), a `data_preview` dict is populated during the daily loop:

```python
data_preview = {"PM2.5": [], "PM10": [], "AOD": [], "NO2": [], "SO2": [], "CO": [], "O3": []}
# For each day:
data_preview["PM2.5"].append({"value": pm25, "timestamp": date_str})
# ... same for all 7 pollutants
```

This dict is returned alongside the prediction and metadata via the `/real-predict` JSON response:

```json
{
  "success": true,
  "prediction": { ... },
  "metadata": { "location": "...", "generated_at": "...", "source": "Google Earth Engine" },
  "data_preview": { "PM2.5": [{"value": 12.5, "timestamp": "2026-04-02"}, ...], ... }
}
```

### Frontend Side
In [script.js](file:///c:/Users/revan/OneDrive/Desktop/Air_Poll_New/air_pollution_app/static/script.js#L158-L249), [renderDataPreview()](file:///c:/Users/revan/OneDrive/Desktop/Air_Poll_New/air_pollution_app/static/script.js#158-250):
1. Shows a **metadata box** (location, source, last-updated time)
2. Creates a **grid of tables** — one per pollutant — showing timestamp + raw value for each of the 5 days

This section is only rendered when `data_preview` **and** `metadata` are both present in the response (i.e., only for real-time predictions, not cached/demo ones).

---

## 4. Complete Data Flow — End to End

```mermaid
sequenceDiagram
    participant User as Browser
    participant Flask as Flask Server (app.py)
    participant GEE as gee_pipeline.py
    participant Predict as predict.py
    participant EE as Google Earth Engine API
    participant Models as Keras Models (.keras)

    User->>Flask: Click "Current Prediction"<br/>GET /real-predict
    Flask->>GEE: get_real_time_prediction()
    
    rect rgb(40, 40, 60)
        Note over GEE,EE: Thread with 60s timeout
        GEE->>EE: Static features (MODIS, SRTM, WorldPop, VIIRS, ESA)
        EE-->>GEE: Mean values per region
        loop For each of 5 days
            GEE->>EE: S5P pollutants (NO₂, SO₂, CO, O₃, AOD)
            EE-->>GEE: Column densities
            GEE->>EE: NOAA GFS weather (temp, humidity, wind, pressure, etc.)
            EE-->>GEE: Weather values
            GEE->>EE: MODIS fire data (MaxFRP)
            EE-->>GEE: Fire emissions
        end
    end
    
    GEE->>GEE: Normalize & reshape to (1,5,10,10,24)
    GEE->>Predict: predict_from_input(input_data)
    
    loop For each of 7 pollutants
        Predict->>Models: model.predict(input_data)
        Models-->>Predict: Normalized prediction
        Predict->>Predict: Denormalize → AQI category
    end
    
    Predict-->>GEE: {PM2.5: {value, unit, aqi, color}, ...}
    GEE-->>Flask: {prediction, metadata, data_preview}
    Flask-->>User: JSON response
    User->>User: renderResults() + renderDataPreview()
```

### The Two Prediction Modes

| Button | Endpoint | Data Source | Shows Preview? |
|--------|----------|-------------|----------------|
| **Get Prediction** | `/predict` | Random sample from [X_test.npy](file:///c:/Users/revan/OneDrive/Desktop/Air_Poll_New/air_pollution_app/data/X_test.npy) | ❌ No |
| **Current Prediction** | `/real-predict` | Live GEE satellite data | ✅ Yes |

---

## 5. Model Details

- **7 separate Keras models** in [models/](file:///c:/Users/revan/OneDrive/Desktop/Air_Poll_New/air_pollution_app/utils/predict.py#82-109), one per pollutant: [pm2.5_best.keras](file:///c:/Users/revan/OneDrive/Desktop/Air_Poll_New/air_pollution_app/models/pm2.5_best.keras), [pm10_best.keras](file:///c:/Users/revan/OneDrive/Desktop/Air_Poll_New/air_pollution_app/models/pm10_best.keras), etc.
- Each model expects input shape [(1, 5, 10, 10, 24)](file:///c:/Users/revan/OneDrive/Desktop/Air_Poll_New/air_pollution_app/app.py#7-11) and outputs a spatial prediction grid
- Output is **averaged** (`np.mean(prediction)`) then **denormalized** back to real-world units
- Each prediction is classified into an **AQI category** (Good → Severe) using CPCB thresholds
- Models are loaded **once** at startup and cached in `models_cache`

---

## 6. Key Observations

> [!WARNING]
> **Coordinate mismatch**: Data is fetched for Mumbai (19.07°N, 72.88°E) but metadata says Delhi (28.70°N, 77.10°E).

> [!NOTE]
> **PM2.5 and PM10 are not directly measured** — they are derived from AOD using simple linear proxies (`PM2.5 = AOD × 80`, `PM10 = PM25 × 2.5`), not from ground-station data.

> [!NOTE]
> **Timeout protection**: The GEE call runs in a `ThreadPoolExecutor` with a 60-second timeout. If it times out, the app falls back to returning an error message ("Using cached/demo data").
