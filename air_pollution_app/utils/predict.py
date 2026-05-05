import os
import random
import logging
import numpy as np

# Try importing tensorflow, but handle the case when it's not installed
try:
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    logging.warning("TensorFlow not found. Model loading will fail unless installed.")

# Set up logging for basic error and info tracking
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# Resolve absolute paths based on the current file location
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_PATH = os.path.join(BASE_DIR, 'data', 'X_test.npy')

# List of pollutants exactly as required to match model file names
POLLUTANTS = ['pm2.5', 'pm10', 'no2', 'so2', 'co', 'o3', 'aod']

# Denormalization statistics mapping
DENORM_STATS = {
    'pm2.5': {'min': 0.0000, 'range': 121.4387},
    'pm10': {'min': 0.0000, 'range': 303.5968},
    'no2': {'min': 81.3311, 'range': 98.0206},
    'so2': {'min': -154.0669, 'range': 1501.9012},
    'co': {'min': 0.0000, 'range': 54174.3775},
    'o3': {'min': 118340.4453, 'range': 19746.5078},
    'aod': {'min': 0.0000, 'range': 1.5180}
}

POLLUTANT_UNITS = {
    'pm2.5': 'AQI',
    'pm10': 'AQI',
    'no2': 'AQI',
    'so2': 'AQI',
    'co': 'AQI',
    'o3': 'AQI',
    'aod': 'unitless'
}

CPCB_THRESHOLDS = {
    'pm2.5': [30, 60, 90, 120, 250],
    'pm10': [50, 100, 250, 350, 430],
    'no2': [40, 80, 180, 280, 400],
    'so2': [40, 80, 380, 800, 1600],
    'co': [1, 2, 10, 17, 34],
    'o3': [50, 100, 168, 208, 748]
}

def denormalize(value, min_val, range_val):
    return value * range_val + min_val

def get_aqi_category(pollutant, value):
    if pollutant == 'aod' or pollutant not in CPCB_THRESHOLDS:
        return "N/A", "Grey"
    
    thresholds = CPCB_THRESHOLDS[pollutant]
    if value <= thresholds[0]:
        return "Good", "Green"
    elif value <= thresholds[1]:
        return "Satisfactory", "Light Green"
    elif value <= thresholds[2]:
        return "Moderate", "Yellow"
    elif value <= thresholds[3]:
        return "Poor", "Orange"
    elif value <= thresholds[4]:
        return "Very Poor", "Red"
    else:
        return "Severe", "Maroon"

# Dictionary dictionary to cache models
models_cache = {}

# Dictionary to cache dataset
dataset_cache = None

def load_models_once():
    """
    Loads all Keras models into global cache at startup.
    Ensures they are loaded only once.
    """
    global models_cache
    if models_cache:
        return
    
    if not TF_AVAILABLE:
        logging.error("TensorFlow is required to load the models. Please ensure tensorflow is installed.")
        return

    for pollutant in POLLUTANTS:
        model_name = f"{pollutant}_best.keras"
        model_path = os.path.join(MODELS_DIR, model_name)
        
        if not os.path.exists(model_path):
            logging.error(f"Model file not found: {model_path}")
            continue
            
        try:
            # We enforce compile=False assuming models will only be used for prediction
            models_cache[pollutant] = load_model(model_path, compile=False)
            logging.info(f"Successfully loaded model: {model_name}")
        except Exception as e:
            logging.error(f"Failed to load model {model_name}: {str(e)}")

# Automatically load models upon module import (at startup)
load_models_once()


def get_dataset():
    """
    Load the X_test.npy dataset. Cache it to avoid repeated I/O on each request.
    """
    global dataset_cache
    if dataset_cache is not None:
        return dataset_cache
        
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Test dataset not found at: {DATA_PATH}")
        
    try:
        dataset_cache = np.load(DATA_PATH)
        return dataset_cache
    except Exception as e:
        raise RuntimeError(f"Failed to load dataset from {DATA_PATH}. Error: {str(e)}")


def classify_pollution_level(mean_value):
    """
    Classify pollution level based on the mean prediction value.
    Rules:
      < 0.4  -> Low
      <= 0.7 -> Moderate
      > 0.7  -> High
    """
    if mean_value < 0.4:
        return "Low"
    elif mean_value <= 0.7:
        return "Moderate"
    else:
        return "High"


def predict_sample():
    """
    Loads one random sample from X_test.npy, predicts for all 7 pollutants,
    and returns a structured dictionary matching the frontend specification.
    """
    if not models_cache:
        logging.error("No models loaded. Check if the 'models' directory is populated.")
        return {"error": "Prediction models are not currently loaded."}

    # 1. Load data
    try:
        X_test = get_dataset()
    except Exception as e:
        logging.error(str(e))
        return {"error": str(e)}

    # Verify input dataset structure assumption - expecting something like (N, 5, 10, 10, 24)
    # The requirement specifically mentions: "Input shape must be: (5, 10, 10, 24)"
    input_shape = (5, 10, 10, 24)
    if X_test.shape[-4:] != input_shape:
         logging.warning(
             f"Dataset shape {X_test.shape} may not match the required sample shape {input_shape}."
         )

    # 2. Select randomly ONE sample 
    # Determine the number of samples in the dataset (first dimension assuming N samples)
    if X_test.shape == input_shape:
        # If the file contains exactly one sample and doesn't have a batch dimension
        sample = X_test
    else:
        # If it has a batch dimension, pick a random index
        num_samples = X_test.shape[0] if len(X_test.shape) > len(input_shape) else 1
        idx = random.randint(0, num_samples - 1)
        sample = X_test[idx] if len(X_test.shape) > len(input_shape) else X_test

    # Reshape it to add batch dimension for Keras 'predict' API -> (1, 5, 10, 10, 24)
    model_input = np.expand_dims(sample, axis=0)
    
    # 3. Predict for each pollutant
    results = {}
    
    for pollutant in POLLUTANTS:
        # If a model for this pollutant failed to load, set error state and skip execution
        if pollutant not in models_cache:
            results[pollutant] = {"value": None, "level": "Model Missing"}
            continue
            
        model = models_cache[pollutant]
        
        try:
            # Predict - output should be a (10, 10) map per the requirements. (Might include batch dim too)
            prediction = model.predict(model_input, verbose=0)
            
            # Post-processing: Compute mean of the prediction output
            mean_value = float(np.mean(prediction))
            
            # Denormalize output
            if pollutant in DENORM_STATS:
                stats = DENORM_STATS[pollutant]
                actual_value = denormalize(mean_value, stats['min'], stats['range'])
                if pollutant in ['o3', 'co']:
                    actual_value = actual_value / 1000.0
                rounded_actual = round(actual_value, 2)
            else:
                rounded_actual = round(mean_value, 2)
            
            unit = POLLUTANT_UNITS.get(pollutant, 'unitless')
            aqi, color = get_aqi_category(pollutant, rounded_actual)
            
            # Format output correctly as per requirement
            results[pollutant.upper()] = {
                "value": rounded_actual,
                "unit": unit,
                "aqi": aqi,
                "color": color
            }
        except Exception as e:
            logging.error(f"Prediction failed for model '{pollutant}': {str(e)}")
            results[pollutant.upper()] = {
                "value": None,
                "unit": "error",
                "aqi": "Error",
                "color": "Grey"
            }
            
    return results

def predict_from_input(input_data):
    """
    Runs trained models on provided input_data (1, 5, 10, 10, 24).
    Averages predictions and categorizes them as Low/Moderate/High.
    """
    if not models_cache:
        logging.error("No models loaded. Check if the 'models' directory is populated.")
        return {"error": "Prediction models are not currently loaded."}

    results = {}
    
    for pollutant in POLLUTANTS:
        if pollutant not in models_cache:
            results[pollutant.upper()] = {"value": None, "Level": "Model Missing"}
            continue
            
        model = models_cache[pollutant]
        
        try:
            prediction = model.predict(input_data, verbose=0)
            mean_value = float(np.mean(prediction))
            
            # Denormalize output
            if pollutant in DENORM_STATS:
                stats = DENORM_STATS[pollutant]
                actual_value = denormalize(mean_value, stats['min'], stats['range'])
                if pollutant in ['o3', 'co']:
                    actual_value = actual_value / 1000.0
                rounded_actual = round(actual_value, 2)
            else:
                rounded_actual = round(mean_value, 2)
            
            unit = POLLUTANT_UNITS.get(pollutant, 'unitless')
            aqi, color = get_aqi_category(pollutant, rounded_actual)
            
            results[pollutant.upper()] = {
                "value": rounded_actual,
                "unit": unit,
                "aqi": aqi,
                "color": color
            }
        except Exception as e:
            logging.error(f"Prediction failed for model '{pollutant}': {str(e)}")
            results[pollutant.upper()] = {
                "value": None,
                "unit": "error",
                "aqi": "Error",
                "color": "Grey"
            }
            
    return results    


def rawconc_to_AQI(pollutant, concentration):
    """
    Converts a raw concentration (µg/m³) to an AQI sub-index value
    using CPCB (India) breakpoint tables.

    Parameters
    ----------
    pollutant : str
        One of 'pm2.5', 'pm10', 'no2', 'so2', 'co', 'o3'.
    concentration : float
        Raw concentration in µg/m³ (co in mg/m³).

    Returns
    -------
    int
        Corresponding AQI sub-index value.
    """
    # CPCB AQI breakpoint table:
    # Each entry: (C_low, C_high, I_low, I_high)
    breakpoints = {
        "pm2.5": [
            (0, 30, 0, 50),
            (31, 60, 51, 100),
            (61, 90, 101, 200),
            (91, 120, 201, 300),
            (121, 250, 301, 400),
            (251, 500, 401, 500),
        ],
        "pm10": [
            (0, 50, 0, 50),
            (51, 100, 51, 100),
            (101, 250, 101, 200),
            (251, 350, 201, 300),
            (351, 430, 301, 400),
            (431, 600, 401, 500),
        ],
        "no2": [
            (0, 40, 0, 50),
            (41, 80, 51, 100),
            (81, 180, 101, 200),
            (181, 280, 201, 300),
            (281, 400, 301, 400),
            (401, 600, 401, 500),
        ],
        "so2": [
            (0, 40, 0, 50),
            (41, 80, 51, 100),
            (81, 380, 101, 200),
            (381, 800, 201, 300),
            (801, 1600, 301, 400),
            (1601, 2400, 401, 500),
        ],
        "co": [
            (0, 1.0, 0, 50),
            (1.1, 2.0, 51, 100),
            (2.1, 10.0, 101, 200),
            (10.1, 17.0, 201, 300),
            (17.1, 34.0, 301, 400),
            (34.1, 50.0, 401, 500),
        ],
        "o3": [
            (0, 50, 0, 50),
            (51, 100, 51, 100),
            (101, 168, 101, 200),
            (169, 208, 201, 300),
            (209, 748, 301, 400),
            (749, 1000, 401, 500),
        ],
    }

    key = pollutant.lower().replace(".", "")
    if key == "pm25":
        key = "pm2.5"

    if key not in breakpoints:
        return 0

    c = concentration
    for c_low, c_high, i_low, i_high in breakpoints[key]:
        if c_low <= c <= c_high:
            aqi = ((i_high - i_low) / (c_high - c_low)) * (c - c_low) + i_low
            return round(aqi)

    # If concentration exceeds the highest breakpoint
    return 500
