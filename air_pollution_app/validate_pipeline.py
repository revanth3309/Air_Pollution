"""
Pipeline Validation Script
==========================
Validates consistency between GEE data pipeline and model prediction pipeline.

Checks:
1. Data consistency (raw -> normalized -> predicted -> denormalized)
2. Preview vs Prediction alignment
3. Negative value detection
4. Data availability per dataset
5. Realistic range assertions
6. NaN/None detection in final output

Usage: python validate_pipeline.py
"""

import sys
import os
import io
import numpy as np

# Fix Windows console encoding for UTF-8 output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Ensure imports work from the air_pollution_app directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.gee_pipeline import (
    find_valid_dates, get_values, safe_val, val_or_zero, ee, 
)
from utils.predict import (
    DENORM_STATS, POLLUTANTS, POLLUTANT_UNITS, denormalize,
    models_cache, predict_from_input
)
import datetime


# ======================================================================
# CONFIG
# ======================================================================
LAT = 28.6139
LON = 77.2090
BUFFER_M = 20000

# Normalization dict from gee_pipeline (feature indices 9-15)
NORM_DICT = {
    9:  {'name': 'pm2.5', 'min': 0.0000,      'range': 121.4387},
    10: {'name': 'pm10',  'min': 0.0000,      'range': 303.5968},
    11: {'name': 'no2',   'min': 81.3311,     'range': 98.0206},
    12: {'name': 'so2',   'min': -154.0669,   'range': 1501.9012},
    13: {'name': 'co',    'min': 0.0000,      'range': 54174.3775},
    14: {'name': 'o3',    'min': 118340.4453, 'range': 19746.5078},
    15: {'name': 'aod',   'min': 0.0000,      'range': 1.5180},
}

# Realistic output ranges for assertions
REALISTIC_RANGES = {
    'PM2.5': (0, 500),
    'PM10':  (0, 600),
    'NO2':   (0, None),  # non-negative
    'SO2':   (0, None),
    'CO':    (0, None),
    'O3':    (0, None),
    'AOD':   (0, None),
}


def separator(title):
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def check_data_availability(region, valid_dates):
    """CHECK 5: Log number of images available for each dataset per date."""
    separator("CHECK 5: DATA AVAILABILITY")
    
    datasets = {
        'AOD (MODIS)':   'MODIS/061/MCD19A2_GRANULES',
        'NO2 (S5P OFFL)': 'COPERNICUS/S5P/OFFL/L3_NO2',
        'SO2 (S5P OFFL)': 'COPERNICUS/S5P/OFFL/L3_SO2',
        'CO (S5P OFFL)':  'COPERNICUS/S5P/OFFL/L3_CO',
        'O3 (S5P OFFL)':  'COPERNICUS/S5P/OFFL/L3_O3',
    }
    
    for date_str in valid_dates:
        print(f"\n  Date: {date_str}")
        start = ee.Date(date_str)
        end = start.advance(1, 'day')
        
        for name, collection_id in datasets.items():
            try:
                count = ee.ImageCollection(collection_id) \
                    .filterDate(start, end) \
                    .filterBounds(region) \
                    .size().getInfo()
                status = "[OK]" if count > 0 else "[--]"
                print(f"    {status} {name}: {count} images")
            except Exception as e:
                print(f"    [ERR] {name}: ERROR - {e}")


def fetch_raw_values(region, date_str):
    """Fetch raw GEE values for a single date (before any normalization)."""
    start_date = ee.Date(date_str)
    end_date = start_date.advance(1, 'day')
    
    raw = {}
    
    # AOD
    aod_img = ee.ImageCollection('MODIS/061/MCD19A2_GRANULES') \
        .filterDate(start_date, end_date) \
        .select('Optical_Depth_047').median()
    aod_val = get_values(aod_img, region, scale=1000) or {}
    raw_aod = safe_val(aod_val.get('Optical_Depth_047'))
    raw['aod'] = max(0.0, raw_aod * 0.001) if raw_aod is not None else 0.0
    raw['pm2.5'] = raw['aod'] * 80.0
    raw['pm10'] = raw['pm2.5'] * 2.5
    
    # Gases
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
    
    raw['no2'] = (raw_no2 * 1e6) if raw_no2 is not None else None
    raw['so2'] = (raw_so2 * 1e6) if raw_so2 is not None else None
    raw['co']  = (raw_co  * 1e6) if raw_co  is not None else None
    raw['o3']  = (raw_o3  * 1e6) if raw_o3  is not None else None
    
    return raw


def normalize_value(raw_val, feat_idx):
    """Apply same normalization as gee_pipeline (feature index based)."""
    if raw_val is None:
        return 0.0
    v = float(raw_val)
    if feat_idx in NORM_DICT:
        info = NORM_DICT[feat_idx]
        v = (v - info['min']) / info['range']
    else:
        if abs(v) > 1.0:
            v = v / (abs(v) + 1.0)
    return max(0.0, min(1.0, v))  # clip


def denormalize_value(norm_val, pollutant):
    """Apply same denormalization as predict.py."""
    if pollutant not in DENORM_STATS:
        return norm_val
    stats = DENORM_STATS[pollutant]
    actual = denormalize(norm_val, stats['min'], stats['range'])
    if pollutant in ['o3', 'co']:
        actual = actual / 1000.0
    return actual


def run_validation():
    """Main validation entry point."""
    region = ee.Geometry.Point([LON, LAT]).buffer(BUFFER_M)
    
    # ==================================================================
    # STEP 1: Find valid dates
    # ==================================================================
    separator("STEP 1: FINDING VALID DATES")
    valid_dates = find_valid_dates(region, max_search_days=15, required_days=5)
    
    if not valid_dates:
        print("  [FAIL] FATAL: No valid dates found in last 15 days!")
        return
    
    print(f"\n  Selected dates: {valid_dates}")
    latest_date = valid_dates[-1]
    print(f"  Latest date for detailed check: {latest_date}")
    
    # ==================================================================
    # CHECK 5: Data availability per dataset
    # ==================================================================
    check_data_availability(region, valid_dates)
    
    # ==================================================================
    # CHECK 1 & 7: Data consistency (raw -> normalized -> predicted -> final)
    # ==================================================================
    separator("CHECK 1 & 7: DATA CONSISTENCY (latest date)")
    
    print(f"\n  Fetching raw GEE values for {latest_date}...")
    raw = fetch_raw_values(region, latest_date)
    
    # Feature index mapping: pollutant -> index in 24-feature vector
    feat_map = {
        'pm2.5': 9, 'pm10': 10, 'no2': 11, 'so2': 12,
        'co': 13, 'o3': 14, 'aod': 15
    }
    
    print(f"\n  {'Pollutant':<10} {'Raw GEE':<16} {'Normalized':<14} {'Denormalized':<16} {'Match?'}")
    print(f"  {'-' * 72}")
    
    consistency_issues = []
    
    for pol in ['pm2.5', 'pm10', 'no2', 'so2', 'co', 'o3', 'aod']:
        raw_val = raw.get(pol)
        idx = feat_map[pol]
        
        if raw_val is None:
            print(f"  {pol:<10} {'None':<16} {'N/A':<14} {'N/A':<16} {'[WARN] No Data'}")
            continue
        
        norm_val = normalize_value(raw_val, idx)
        denorm_val = denormalize_value(norm_val, pol)
        
        # Check: is raw ~ denormalized? (same scale)
        if raw_val != 0:
            error_pct = abs(denorm_val - raw_val) / abs(raw_val) * 100
        else:
            error_pct = 0 if denorm_val == 0 else 100
        
        match = "[OK]" if error_pct < 20 else f"[WARN] {error_pct:.1f}% diff"
        
        if error_pct >= 20:
            consistency_issues.append((pol, raw_val, denorm_val, error_pct))
        
        print(f"  {pol:<10} {raw_val:<16.4f} {norm_val:<14.6f} {denorm_val:<16.4f} {match}")
    
    # ==================================================================
    # CHECK 2: Normalized values range
    # ==================================================================
    separator("CHECK 2: NORMALIZED VALUE RANGES")
    
    all_pass = True
    for pol in ['pm2.5', 'pm10', 'no2', 'so2', 'co', 'o3', 'aod']:
        raw_val = raw.get(pol)
        if raw_val is None:
            continue
        idx = feat_map[pol]
        norm_val = normalize_value(raw_val, idx)
        in_range = 0.0 <= norm_val <= 1.0
        status = "[OK]" if in_range else "[FAIL]"
        if not in_range:
            all_pass = False
        print(f"  {status} {pol}: normalized = {norm_val:.6f} (0-1 range: {'YES' if in_range else 'NO'})")
    
    print(f"\n  {'[OK] All normalized values in [0, 1]' if all_pass else '[FAIL] Some values out of range!'}")
    
    # ==================================================================
    # CHECK 4: Negative value detection
    # ==================================================================
    separator("CHECK 4: NEGATIVE VALUE CHECK")
    
    found_neg = False
    for pol in ['no2', 'so2', 'co', 'o3', 'pm2.5', 'pm10', 'aod']:
        val = raw.get(pol)
        if val is not None and val < 0:
            print(f"  [FAIL] {pol}: negative value {val:.6f} -> corrected to 0.0")
            found_neg = True
    
    if not found_neg:
        print("  [OK] No negative values detected in raw GEE data")
    
    # ==================================================================
    # RUN MODEL PREDICTION
    # ==================================================================
    separator("RUNNING MODEL PREDICTION")
    
    if not models_cache:
        print("  [FAIL] No models loaded -- cannot run prediction check")
        return
    
    # Build full pipeline input using get_real_time_input
    from utils.gee_pipeline import get_real_time_input
    print("  Fetching full pipeline input (this may take ~60s)...")
    
    input_data, data_preview, _, _ = get_real_time_input()
    print(f"  Input shape: {input_data.shape}")
    
    # Run predictions
    predictions = predict_from_input(input_data)
    
    # ==================================================================
    # CHECK 1 (cont): Model output before/after inverse transform
    # ==================================================================
    separator("CHECK 1 (cont): MODEL OUTPUT DETAIL")
    
    print(f"\n  {'Pollutant':<10} {'Raw Model Out':<16} {'After Denorm':<16} {'After /1000':<14} {'Unit'}")
    print(f"  {'-' * 72}")
    
    for pol_key in POLLUTANTS:
        if pol_key not in models_cache:
            continue
        
        model = models_cache[pol_key]
        pred_raw = model.predict(input_data, verbose=0)
        mean_raw = float(np.mean(pred_raw))
        
        stats = DENORM_STATS.get(pol_key, None)
        if stats:
            after_denorm = denormalize(mean_raw, stats['min'], stats['range'])
            if pol_key in ['o3', 'co']:
                final_val = after_denorm / 1000.0
                print(f"  {pol_key:<10} {mean_raw:<16.6f} {after_denorm:<16.4f} {final_val:<14.4f} {POLLUTANT_UNITS.get(pol_key, '')}")
            else:
                final_val = after_denorm
                print(f"  {pol_key:<10} {mean_raw:<16.6f} {after_denorm:<16.4f} {'N/A':<14} {POLLUTANT_UNITS.get(pol_key, '')}")
        else:
            print(f"  {pol_key:<10} {mean_raw:<16.6f} {'N/A':<16} {'N/A':<14}")
    
    # ==================================================================
    # CHECK 3: Preview vs Prediction comparison
    # ==================================================================
    separator("CHECK 3: PREVIEW vs PREDICTION")
    
    print(f"\n  {'Pollutant':<10} {'Preview (latest)':<18} {'Prediction':<16} {'Error %':<12} {'Status'}")
    print(f"  {'-' * 72}")
    
    warnings_count = 0
    for pol_upper in ['PM2.5', 'PM10', 'AOD', 'NO2', 'SO2', 'CO', 'O3']:
        # Latest preview value
        preview_entries = data_preview.get(pol_upper, [])
        if not preview_entries:
            continue
        preview_val = preview_entries[-1].get('value')
        
        # Prediction value
        pred_info = predictions.get(pol_upper, {})
        pred_val = pred_info.get('value') if isinstance(pred_info, dict) else None
        
        if preview_val is None or pred_val is None:
            print(f"  {pol_upper:<10} {'No Data':<18} {str(pred_val):<16} {'N/A':<12} {'[WARN] Missing'}")
            continue
        
        if preview_val != 0:
            err_pct = abs(pred_val - preview_val) / abs(preview_val) * 100
        else:
            err_pct = 0 if pred_val == 0 else 100
        
        status = "[OK]" if err_pct <= 20 else "[WARN] HIGH DIFF"
        if err_pct > 20:
            warnings_count += 1
        
        print(f"  {pol_upper:<10} {preview_val:<18.4f} {pred_val:<16.4f} {err_pct:<12.1f} {status}")
    
    if warnings_count > 0:
        print(f"\n  [WARN] {warnings_count} pollutants have >20% difference between preview and prediction")
        print("  Note: This is expected -- preview shows RAW GEE values, predictions are model outputs.")
    else:
        print(f"\n  [OK] All preview/prediction values within 20% tolerance")
    
    # ==================================================================
    # CHECK 6: Final assertions
    # ==================================================================
    separator("CHECK 6: FINAL ASSERTIONS")
    
    all_pass = True
    for pol_upper, (low, high) in REALISTIC_RANGES.items():
        pred_info = predictions.get(pol_upper, {})
        val = pred_info.get('value') if isinstance(pred_info, dict) else None
        
        if val is None:
            print(f"  [FAIL] {pol_upper}: value is None")
            all_pass = False
            continue
        
        if np.isnan(val):
            print(f"  [FAIL] {pol_upper}: value is NaN")
            all_pass = False
            continue
        
        if low is not None and val < low:
            print(f"  [FAIL] {pol_upper}: {val} < {low} (below minimum)")
            all_pass = False
        elif high is not None and val > high:
            print(f"  [FAIL] {pol_upper}: {val} > {high} (above maximum)")
            all_pass = False
        else:
            range_str = f"[{low}, {high if high else 'inf'}]"
            print(f"  [OK] {pol_upper}: {val:.2f} -- within {range_str}")
    
    # Check model input for NaN
    has_nan = np.any(np.isnan(input_data))
    has_none = np.any(input_data == None)
    print(f"\n  Model input NaN check: {'[FAIL] NaN found!' if has_nan else '[OK] No NaN'}")
    print(f"  Model input None check: {'[FAIL] None found!' if has_none else '[OK] No None'}")
    
    if all_pass and not has_nan:
        print(f"\n  === ALL ASSERTIONS PASSED ===")
    else:
        print(f"\n  === SOME ASSERTIONS FAILED - review above ===")
    
    # ==================================================================
    # SUMMARY
    # ==================================================================
    separator("VALIDATION SUMMARY")
    print(f"""
  Valid dates found:   {len(valid_dates)}/5
  Latest date tested:  {latest_date}
  Consistency issues:  {len(consistency_issues)}
  Negative values:     {'Yes' if found_neg else 'No'}
  Prediction warnings: {warnings_count}
  All assertions:      {'PASSED' if all_pass else 'FAILED'}
    """)
    
    if consistency_issues:
        print("  Consistency issues detail:")
        for pol, raw_v, denorm_v, err in consistency_issues:
            print(f"    {pol}: raw={raw_v:.4f} vs denorm={denorm_v:.4f} ({err:.1f}% diff)")


if __name__ == "__main__":
    print("=" * 70)
    print("  AIR POLLUTION PIPELINE VALIDATION")
    print(f"  Timestamp: {datetime.datetime.now().isoformat()}")
    print(f"  Location: {LAT}, {LON}")
    print("=" * 70)
    
    run_validation()
