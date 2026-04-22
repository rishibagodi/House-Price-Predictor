"""Flask backend for the India house price predictor web app.

The app loads:
1. The trained Random Forest model from model.pkl
2. The label encoders from encoders.pkl (needed to encode categorical features)

It exposes a single POST /predict endpoint that accepts JSON input from the frontend.
"""

from pathlib import Path

import joblib
import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS


app = Flask(__name__)
CORS(app)

MODEL_PATH = Path(__file__).with_name("model.pkl")
ENCODERS_PATH = Path(__file__).with_name("encoders.pkl")


def load_model():
    """Load the trained Random Forest model from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "model.pkl was not found. Run: python generate_dataset.py && python train_model.py"
        )
    return joblib.load(MODEL_PATH)


def load_encoders():
    """Load the label encoders from disk.
    
    The encoders were created during training to convert categorical values
    (City, Locality, Furnishing) into numbers that the model can understand.
    """
    if not ENCODERS_PATH.exists():
        raise FileNotFoundError(
            "encoders.pkl was not found. Run: python generate_dataset.py && python train_model.py"
        )
    return joblib.load(ENCODERS_PATH)


# Load model and encoders on startup
model = load_model()
label_encoders = load_encoders()

# Define the expected input fields and their order (must match training)
EXPECTED_FIELDS = [
    "city",
    "locality",
    "bhk",
    "area_sqft",
    "bathrooms",
    "floor",
    "total_floors",
    "age_of_property",
    "furnishing",
    "parking",
]

# Categorical fields that need encoding
CATEGORICAL_FIELDS = ["city", "locality", "furnishing"]


@app.route("/")
def home():
    """Serve the single-page frontend HTML."""
    return send_from_directory(Path(__file__).parent, "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """Predict house price for the provided India housing features.
    
    Expects JSON with fields:
    - city, locality, bhk, area_sqft, bathrooms, floor, total_floors, 
      age_of_property, furnishing, parking
    
    Returns JSON with:
    - predicted_price_lakhs: price in lakhs
    - predicted_price_crores: price in crores (for convenience)
    """
    try:
        try:
            data = request.get_json(force=True)
        except Exception:
            return jsonify({"error": "Request body must be valid JSON."}), 400

        if not isinstance(data, dict):
            return jsonify({"error": "JSON body must be an object with feature values."}), 400

        # Check that all required fields are present
        missing_fields = [field for field in EXPECTED_FIELDS if field not in data]
        if missing_fields:
            return jsonify({"error": f"Missing fields: {', '.join(missing_fields)}"}), 400

        # Prepare feature values in the same order as training
        feature_values = []

        for field in EXPECTED_FIELDS:
            if field in CATEGORICAL_FIELDS:
                # For categorical fields, encode the string value to a number
                value = data[field]
                encoder = label_encoders[field.capitalize()]
                try:
                    # Convert to number using the encoder
                    encoded_value = encoder.transform([value])[0]
                    feature_values.append(encoded_value)
                except ValueError:
                    return jsonify({
                        "error": f"Invalid value '{value}' for {field}. "
                                f"Valid options: {', '.join(encoder.classes_)}"
                    }), 400
            else:
                # For numerical fields, convert to float
                feature_values.append(float(data[field]))

        # Make the prediction
        input_array = np.array([feature_values])
        predicted_price_lakhs = float(model.predict(input_array)[0])

        # Convert to crores for display (1 crore = 100 lakhs)
        predicted_price_crores = predicted_price_lakhs / 100.0

        return jsonify({
            "predicted_price_lakhs": round(predicted_price_lakhs, 2),
            "predicted_price_crores": round(predicted_price_crores, 2),
        })
    except Exception as exc:
        app.logger.exception("Unexpected error while generating a prediction")
        return jsonify({"error": f"Prediction failed unexpectedly: {str(exc)}"}), 500


if __name__ == "__main__":
    print("Starting India House Price Predictor Flask app...")
    print("Open http://127.0.0.1:5000 in your browser")
    app.run(debug=True)