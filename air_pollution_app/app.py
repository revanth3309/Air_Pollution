from flask import Flask, render_template, jsonify
from utils.predict import predict_sample
from utils.data_source import get_data

app = Flask(__name__)

@app.route("/")
def index():
    """Render the main UI."""
    return render_template("index.html")

@app.route("/predict", methods=["GET"])
def predict():
    """
    Handle prediction request.
    Calls predict_sample() from utils/predict.py
    and returns the result as JSON.
    """
    try:
        result = predict_sample()
        return jsonify({
            "success": True,
            "prediction": result
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route("/real-predict", methods=["GET"])
def real_predict():
    """
    Handle real-time prediction using WAQI API.
    Falls back to ML model if the API is unavailable.
    """
    try:
        result = get_data(source="api")
        if isinstance(result, dict) and "error" in result:
             return jsonify({
                 "success": False,
                 "error": result["error"]
             }), 500

        # get_data() returns { prediction, metadata, data_preview }
        # when the API succeeds, or a flat dict from the model fallback.
        if "prediction" in result:
            return jsonify({
                "success": True,
                "prediction": result["prediction"],
                "metadata": result.get("metadata", {}),
                "data_preview": result.get("data_preview", {}),
            })

        return jsonify({
            "success": True,
            "prediction": result,
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

if __name__ == "__main__":
    # Ensure debug mode is enabled
    app.run(debug=True)
