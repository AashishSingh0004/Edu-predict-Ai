
from flask import Flask, request, jsonify
import pandas as pd
import joblib
import os

app = Flask(__name__)

MODEL_PATH = "models/edupredict_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Trained model not found. Run train_model.py first."
    )

# Load trained model
saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
features = saved_data["features"]


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "application": "EduPredict AI",
        "message": "Student Risk Prediction API is running",
        "status": "Active"
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": True
    })


@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "error": "Send a valid JSON object"
            }), 400

        missing = [
            feature for feature in features
            if feature not in data
        ]

        if missing:
            return jsonify({
                "error": "Missing required features",
                "missing_features": missing
            }), 400

        # Prepare input in training feature order
        input_data = pd.DataFrame(
            [[data[f] for f in features]],
            columns=features
        )

        # Validate numerical values
        input_data = input_data.apply(
            pd.to_numeric,
            errors="raise"
        )

        if input_data.isnull().any().any():
            return jsonify({
                "error": "Feature values cannot be empty"
            }), 400

        # Model prediction
        prediction = model.predict(input_data)[0]

        probabilities = model.predict_proba(input_data)[0]

        probability_result = {
            str(label): round(float(prob), 4)
            for label, prob in zip(
                model.classes_,
                probabilities
            )
        }

        dropout_probability = probability_result.get(
            "Dropout", 0.0
        )

        # Initial project-defined risk bands
        if dropout_probability >= 0.60:
            risk_level = "HIGH"
        elif dropout_probability >= 0.30:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        return jsonify({
            "student_prediction": str(prediction),
            "dropout_probability": round(
                dropout_probability * 100, 2
            ),
            "risk_level": risk_level,
            "class_probabilities": probability_result,
            "model": "Random Forest"
        })

    except (ValueError, TypeError) as error:
        return jsonify({
            "error": "Invalid input values",
            "details": str(error)
        }), 400

    except Exception as error:
        return jsonify({
            "error": "Prediction failed",
            "details": str(error)
        }), 500


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
