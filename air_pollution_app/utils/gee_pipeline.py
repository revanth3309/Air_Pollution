import ee
import datetime
import numpy as np
import concurrent.futures

# ── Location Config (change ONLY here to switch city) ────────────────────────
CITY = "Delhi"
LAT  = 28.6139
LON  = 77.2090

# ─────────────────────────────────────────────────────────────────────────────

# 1. Initialize Earth Engine
try:
    ee.Initialize()
except Exception as e:
    print(f"Earth Engine initialization failed: {e}")

def get_values(image, region, scale=10000):
    """
    Helper to reduce region and extract mean for multiple bands at once,
    handling missing values gracefully.
    """
    try:
        stat = image.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=region,
            scale=scale,
            maxPixels=1e9
        )
        return stat.getInfo()
    except Exception as e:
        return {}

def safe_val(val):
    """Returns None for missing/invalid data instead of masking with 0."""
    if val is None:
        return None
    try:
        fval = float(val)
        if np.isnan(fval) or fval == -999:
            return None
        return fval
    except (TypeError, ValueError):
        return None

def val_or_zero(val):
    """For model input: convert None to 0.0."""
    return 0.0 if val is None else float(val)

def find_valid_dates(region, max_search_days=15, required_days=5):
    """
    Search the last `max_search_days` days and return up to `required_days`
    dates where MODIS AOD data is confirmed available via .size() check.
    Returns dates in chronological order (oldest first).
    """
    today = datetime.datetime.utcnow().date()
    valid_dates = []
    
    print(f"[DATE DISCOVERY] Searching last {max_search_days} days for valid satellite data...")
    
    for i in range(1, max_search_days + 1):
        if len(valid_dates) >= required_days:
            break
            
        candidate = today - datetime.timedelta(days=i)
        date_str = candidate.strftime('%Y-%m-%d')
        start = ee.Date(date_str)
        end = start.advance(1, 'day')
        
        try:
            aod_count = ee.ImageCollection('MODIS/061/MCD19A2_GRANULES') \
                .filterDate(start, end) \
                .filterBounds(region) \
                .size().getInfo()
            
            if aod_count > 0:
                valid_dates.append(date_str)
                print(f"  ✓ {date_str} — AOD images: {aod_count}")
            else:
                print(f"  ✗ {date_str} — no AOD data")
        except Exception as e:
            print(f"  ✗ {date_str} — error checking: {e}")
    
    # Return in chronological order (oldest first)
    valid_dates.reverse()
    
    print(f"[DATE DISCOVERY] Found {len(valid_dates)} valid dates: {valid_dates}")
    return valid_dates


def get_real_time_input():
    """
    Fetches air pollution + weather + static data from Google Earth Engine
    using a dynamic rolling window: searches last 15 days, selects up to 5
    days with confirmed MODIS AOD data availability.
    
    Output shape: (1, 5, 10, 10, 24) — matching the training data format.
    If fewer than 5 valid days found, pads by repeating the last valid day.
    """
    lat = LAT
    lon = LON
    buffer_m = 20000  # 20km
    
    region = ee.Geometry.Point([lon, lat]).buffer(buffer_m)
    
    # === STEP 1: Find valid dates with confirmed satellite data ===
    valid_dates = find_valid_dates(region, max_search_days=15, required_days=5)
    
    if len(valid_dates) == 0:
        raise RuntimeError("No valid satellite data found in the last 15 days.")
    
    print(f"\nUsing {len(valid_dates)} valid dates for data extraction: {valid_dates}")
    
    # === STATIC FEATURES (9) ===
    # 1. land_cover
    lc_img = ee.ImageCollection('MODIS/061/MCD12Q1').first().select('LC_Type1')
    lc_val = get_values(lc_img, region, scale=500)
    land_cover = val_or_zero(safe_val(lc_val.get('LC_Type1') if lc_val else None))
    
    # 2-4. elevation, slope, aspect
    dem = ee.Image('USGS/SRTMGL1_003')
    terrain_img = ee.Image.cat([dem.select('elevation'), ee.Terrain.slope(dem), ee.Terrain.aspect(dem)])
    terrain_val = get_values(terrain_img, region, scale=30) or {}
    
    elevation = val_or_zero(safe_val(terrain_val.get('elevation')))
    slope = val_or_zero(safe_val(terrain_val.get('slope')))
    aspect = val_or_zero(safe_val(terrain_val.get('aspect')))
    
    # 5. population_density
    pop_img = ee.ImageCollection('WorldPop/GP/100m/pop').filterBounds(region).first().select('population')
    pop_val = get_values(pop_img, region, scale=100)
    population_density = val_or_zero(safe_val(pop_val.get('population') if pop_val else None))
    
    # 6. nighttime_lights
    nl_img = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG').first().select('avg_rad')
    nl_val = get_values(nl_img, region, scale=500)
    nighttime_lights = val_or_zero(safe_val(nl_val.get('avg_rad') if nl_val else None))
    
    # 7. ndvi_mean
    ndvi_img = ee.ImageCollection('MODIS/061/MOD13A2').first().select('NDVI')
    ndvi_val = get_values(ndvi_img, region, scale=1000)
    ndvi_mean = val_or_zero(safe_val(ndvi_val.get('NDVI') if ndvi_val else None))
    
    # 8. urban_fraction (ESA WorldCover Map == 50)
    try:
        urban_img = ee.ImageCollection("ESA/WorldCover/v100").first().select('Map').eq(50)
        urban_val = get_values(urban_img, region, scale=10)
        urban_fraction = val_or_zero(safe_val(urban_val.get('Map') if urban_val else None))
    except:
        urban_fraction = 0.0
        
    # 9. industrial_areas
    industrial_areas = 0.0
    
    static_features = [
        land_cover, elevation, slope, aspect, population_density,
        nighttime_lights, ndvi_mean, urban_fraction, industrial_areas
    ]
    
    # === DYNAMIC FEATURES (15 per day) ===
    all_days_features = []
    data_preview = {"PM2.5": [], "PM10": [], "AOD": [], "NO2": [], "SO2": [], "CO": [], "O3": []}
    
    FEATURE_NAMES = [
        "land_cover", "elevation", "slope", "aspect", "population_density",
        "nighttime_lights", "ndvi_mean", "urban_fraction", "industrial_areas",
        "pm25", "pm10", "no2", "so2", "co", "o3", "aod",
        "temp_2m", "relative_humidity", "wind_speed_10m", "wind_direction_10m",
        "surface_pressure", "precipitation", "solar_radiation", "fire_emissions"
    ]
    
    for date_str in valid_dates:
        start_date = ee.Date(date_str)
        end_date = start_date.advance(1, 'day')
        
        print(f"\n--- Extracting data for {date_str} ---")
        
        # --- MODIS AOD (confirmed available via find_valid_dates) ---
        aod_img = ee.ImageCollection('MODIS/061/MCD19A2_GRANULES') \
            .filterDate(start_date, end_date) \
            .select('Optical_Depth_047') \
            .median()
        
        aod_val = get_values(aod_img, region, scale=1000) or {}
        raw_aod = safe_val(aod_val.get('Optical_Depth_047'))
        aod = max(0.0, raw_aod * 0.001) if raw_aod is not None else 0.0
        
        pm25 = aod * 80.0
        pm10 = pm25 * 2.5
        
        print(f"  AOD: {aod:.4f} | PM2.5: {pm25:.2f} | PM10: {pm10:.2f}")
        
        # --- S5P OFFL gases (scaled to µmol/m²) ---
        no2_img = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_NO2') \
            .filterDate(start_date, end_date) \
            .select('NO2_column_number_density').median()
        
        so2_img = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_SO2') \
            .filterDate(start_date, end_date) \
            .select('SO2_column_number_density').median()
        
        co_img = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_CO') \
            .filterDate(start_date, end_date) \
            .select('CO_column_number_density').median()
        
        o3_img = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_O3') \
            .filterDate(start_date, end_date) \
            .select('O3_column_number_density').median()
        
        s5p_img = ee.Image.cat([no2_img, so2_img, co_img, o3_img])
        s5p_val = get_values(s5p_img, region, scale=5000) or {}
        
        raw_no2 = safe_val(s5p_val.get('NO2_column_number_density'))
        raw_so2 = safe_val(s5p_val.get('SO2_column_number_density'))
        raw_co  = safe_val(s5p_val.get('CO_column_number_density'))
        raw_o3  = safe_val(s5p_val.get('O3_column_number_density'))
        
        no2 = (raw_no2 * 1e6) if raw_no2 is not None else None
        so2 = (raw_so2 * 1e6) if raw_so2 is not None else None
        co  = (raw_co  * 1e6) if raw_co  is not None else None
        o3  = (raw_o3  * 1e6) if raw_o3  is not None else None
        
        print(f"  NO2: {no2} | SO2: {so2} | CO: {co} | O3: {o3}")
        
        # Preview: use actual values (None = No Data in UI)
        data_preview["PM2.5"].append({"value": pm25, "timestamp": date_str})
        data_preview["PM10"].append({"value": pm10, "timestamp": date_str})
        data_preview["AOD"].append({"value": aod, "timestamp": date_str})
        data_preview["NO2"].append({"value": no2, "timestamp": date_str})
        data_preview["SO2"].append({"value": so2, "timestamp": date_str})
        data_preview["CO"].append({"value": co, "timestamp": date_str})
        data_preview["O3"].append({"value": o3, "timestamp": date_str})
        
        # --- Weather (NOAA GFS) ---
        gfs_bands = [
            'temperature_2m_above_ground', 'relative_humidity_2m_above_ground', 
            'u_component_of_wind_10m_above_ground', 'v_component_of_wind_10m_above_ground',
            'surface_pressure', 'total_precipitation_surface', 'downward_shortwave_radiation_flux'
        ]
        gfs_img = ee.ImageCollection('NOAA/GFS025').filterDate(start_date, end_date).select(gfs_bands).median()
        gfs_val = get_values(gfs_img, region, scale=5000) or {}
        
        temp_2m = val_or_zero(safe_val(gfs_val.get('temperature_2m_above_ground')))
        relative_humidity = val_or_zero(safe_val(gfs_val.get('relative_humidity_2m_above_ground')))
        
        u_wind = val_or_zero(safe_val(gfs_val.get('u_component_of_wind_10m_above_ground')))
        v_wind = val_or_zero(safe_val(gfs_val.get('v_component_of_wind_10m_above_ground')))
        wind_speed_10m = float(np.sqrt(u_wind**2 + v_wind**2))
        wind_direction_10m = float((np.arctan2(u_wind, v_wind) * 180 / np.pi) % 360)
        
        surface_pressure = val_or_zero(safe_val(gfs_val.get('surface_pressure')))
        precipitation = val_or_zero(safe_val(gfs_val.get('total_precipitation_surface')))
        solar_radiation = val_or_zero(safe_val(gfs_val.get('downward_shortwave_radiation_flux')))
        
        # --- Fire emissions ---
        fire_img = ee.ImageCollection('MODIS/061/MOD14A1').filterDate(start_date, end_date).select('MaxFRP').median()
        fire_val = get_values(fire_img, region, scale=5000) or {}
        fire_emissions = val_or_zero(safe_val(fire_val.get('MaxFRP')))
        
        # Model input: convert None → 0.0
        dynamic_features = [
            val_or_zero(pm25), val_or_zero(pm10), val_or_zero(no2), val_or_zero(so2),
            val_or_zero(co), val_or_zero(o3), val_or_zero(aod),
            temp_2m, relative_humidity, wind_speed_10m, wind_direction_10m,
            surface_pressure, precipitation, solar_radiation, fire_emissions
        ]
        
        daily_vector = static_features + dynamic_features
        
        assert len(daily_vector) == 24, f"Expected 24 features, got {len(daily_vector)}"
        
        print(f"  Feature count: {len(daily_vector)} ✓")
        
        if date_str == valid_dates[0]: 
            print(f"  Feature order: {FEATURE_NAMES}")
            
        all_days_features.append(daily_vector)
    
    # === PAD TO 5 DAYS IF NEEDED ===
    num_valid = len(all_days_features)
    if num_valid < 5:
        print(f"\n[PADDING] Only {num_valid} valid days found, padding to 5 by repeating last day")
        last_day = all_days_features[-1]
        while len(all_days_features) < 5:
            all_days_features.append(last_day)
    
    data = np.array(all_days_features, dtype=np.float32)
    print(f"\nCombined array shape: {data.shape}")
    
    # Missing value handling
    data[data == -999.0] = 0.0
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Normalization
    norm_dict = {
        9: {'min': 0.0000, 'range': 121.4387},
        10: {'min': 0.0000, 'range': 303.5968},
        11: {'min': 81.3311, 'range': 98.0206},
        12: {'min': -154.0669, 'range': 1501.9012},
        13: {'min': 0.0000, 'range': 54174.3775},
        14: {'min': 118340.4453, 'range': 19746.5078},
        15: {'min': 0.0000, 'range': 1.5180}
    }
    
    for i in range(24):
        col_data = data[:, i]
        
        if np.any(col_data > 1.0) or np.any(col_data < 0.0):
            if i in norm_dict:
                b_min = norm_dict[i]['min']
                b_range = norm_dict[i]['range']
                col_data = (col_data - b_min) / b_range
            else:
                col_data = col_data / (np.abs(col_data) + 1.0)
                
            data[:, i] = col_data

    # Clipping
    data = np.clip(data, 0.0, 1.0)
    
    # Final sanity check
    data = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=0.0)
    
    # Final output format: (5, 24) → (1, 5, 10, 10, 24)
    data = data.reshape(5, 24).astype(np.float32)
    data = data.reshape(5, 1, 1, 24)
    data = np.tile(data, (1, 10, 10, 1))
    final_input = np.expand_dims(data, axis=0)
    
    return final_input, data_preview, lat, lon

def get_real_time_prediction():
    """
    Fetches real-time environmental data, formats it into prediction inputs,
    and returns model predictions formatted for the frontend, with a timeout fail-safe.
    """
    try:
        from utils.predict import predict_from_input
        
        # Applying a timeout mechanism to the blocking GEE execution wrapper
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(get_real_time_input)
            try:
                # 120-second timeout: rolling window adds availability checks
                input_data, data_preview, lat, lon = future.result(timeout=120)
            except concurrent.futures.TimeoutError:
                return {"error": "Using cached/demo data"}
        
        # Pass result to prediction pipeline
        prediction = predict_from_input(input_data)
        
        return {
            "prediction": prediction,
            "metadata": {
                "location": CITY,
                "generated_at": datetime.datetime.utcnow().isoformat(),
                "source": "Google Earth Engine"
            },
            "data_preview": data_preview
        }
        
    except Exception as e:
        return {"error": f"Google Earth Engine Error: {str(e)}"}

if __name__ == "__main__":
    data, preview, lat, lon = get_real_time_input()
    print("Fetched Data Shape:", data.shape)
