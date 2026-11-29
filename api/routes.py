import os
import pandas as pd

from flask import Blueprint, request, jsonify

from werkzeug.utils import secure_filename

from models.failure_prediction import FailurePredictionModel
from models.rul_prediction import RULPredictionModel
from models.anomaly_detection import AnomalyDetectionModel
from models.fault_classification import FaultClassificationModel
from models.model_registry import ModelRegistry
from models.prediction_service import PredictionService
from models.model_evaluation import ModelEvaluator

# -----------------------------------------
# API CONFIGURATION
# -----------------------------------------

api = Blueprint("nexus_api", __name__)

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

UPLOAD_FOLDER = os.path.join(
    BASE_DIR,
    "uploads"
)

ARTIFACT_FOLDER = os.path.join(
    BASE_DIR,
    "models",
    "artifacts"
)

registry = ModelRegistry(ARTIFACT_FOLDER)

prediction_service = PredictionService(ARTIFACT_FOLDER)
evaluator = ModelEvaluator()

# -----------------------------------------
# DATASET LOADER
# -----------------------------------------

def load_dataset(filename):

    safe_filename = secure_filename(filename)

    if not safe_filename:
        raise ValueError("Invalid filename.")

    filepath = os.path.join(
        UPLOAD_FOLDER,
        safe_filename
    )

    if not os.path.isfile(filepath):
        raise FileNotFoundError("Dataset not found.")

    extension = safe_filename.rsplit(".", 1)[-1].lower()

    if extension == "csv":
        return pd.read_csv(filepath)

    if extension == "xlsx":
        return pd.read_excel(filepath)

    raise ValueError("Unsupported dataset format.")


# -----------------------------------------
# COMMON TRAINING RESPONSE
# -----------------------------------------

def training_response(model_name, model, metrics):

    registry.register_model(
        model_name,
        model,
        metrics
    )

    return jsonify({
        "success": True,
        "message": "Model trained and registered successfully.",
        "model_name": model_name,
        "metrics": metrics
    })


# -----------------------------------------
# FAILURE PREDICTION API
# -----------------------------------------

@api.route("/api/models/train/failure", methods=["POST"])
def train_failure_model():

    try:

        data = request.get_json(silent=True) or {}

        filename = data.get("filename")
        target = data.get("target_column")

        if not filename or not target:
            return jsonify({
                "success": False,
                "error": "Filename and target_column are required."
            }), 400

        dataframe = load_dataset(filename)

        model = FailurePredictionModel()

        metrics = model.train(
            dataframe,
            target
        )

        return training_response(
            "failure_prediction",
            model,
            metrics
        )

    except Exception as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400


# -----------------------------------------
# RUL PREDICTION API
# -----------------------------------------

@api.route("/api/models/train/rul", methods=["POST"])
def train_rul_model():

    try:

        data = request.get_json(silent=True) or {}

        filename = data.get("filename")
        target = data.get("target_column", "RUL")

        if not filename:
            return jsonify({
                "success": False,
                "error": "Filename is required."
            }), 400

        dataframe = load_dataset(filename)

        model = RULPredictionModel()

        metrics = model.train(
            dataframe,
            target
        )

        return training_response(
            "rul_prediction",
            model,
            metrics
        )

    except Exception as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400


# -----------------------------------------
# ANOMALY DETECTION API
# -----------------------------------------

@api.route("/api/models/train/anomaly", methods=["POST"])
def train_anomaly_model():

    try:

        data = request.get_json(silent=True) or {}

        filename = data.get("filename")

        contamination = float(
            data.get("contamination", 0.05)
        )

        if not filename:
            return jsonify({
                "success": False,
                "error": "Filename is required."
            }), 400

        dataframe = load_dataset(filename)

        model = AnomalyDetectionModel()

        metrics = model.train(
            dataframe,
            contamination
        )

        return training_response(
            "anomaly_detection",
            model,
            metrics
        )

    except Exception as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400


# -----------------------------------------
# FAULT CLASSIFICATION API
# -----------------------------------------

@api.route("/api/models/train/fault", methods=["POST"])
def train_fault_model():

    try:

        data = request.get_json(silent=True) or {}

        filename = data.get("filename")
        target = data.get(
            "target_column",
            "Fault_Type"
        )

        if not filename:
            return jsonify({
                "success": False,
                "error": "Filename is required."
            }), 400

        dataframe = load_dataset(filename)

        model = FaultClassificationModel()

        metrics = model.train(
            dataframe,
            target
        )

        return training_response(
            "fault_classification",
            model,
            metrics
        )

    except Exception as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400


# -----------------------------------------
# REGISTERED MODELS API
# -----------------------------------------

@api.route("/api/models", methods=["GET"])
def list_models():

    return jsonify({
        "success": True,
        "models": registry.list_models()
    })
# -----------------------------------------
# MODEL PREDICTION API
# -----------------------------------------

@api.route("/api/models/predict", methods=["POST"])
def predict_with_model():

    try:
        data = request.get_json(silent=True) or {}

        model_name = data.get("model_name")
        input_data = data.get("input_data")

        if not model_name or input_data is None:
            return jsonify({
                "success": False,
                "error": "Model name and input data are required."
            }), 400

        result = prediction_service.predict(
            model_name,
            input_data
        )

        return jsonify(result)

    except FileNotFoundError as error:
        return jsonify({
            "success": False,
            "error": str(error)
        }), 404

    except (ValueError, TypeError) as error:
        return jsonify({
            "success": False,
            "error": str(error)
        }), 400

    except Exception:
        return jsonify({
            "success": False,
            "error": "Prediction failed. Check the model and input data."
        }), 500
# -----------------------------------------
# MODEL EVALUATION API
# -----------------------------------------

@api.route("/api/models/evaluate", methods=["POST"])
def evaluate_model():

    try:
        data = request.get_json(silent=True) or {}

        task_type = data.get("task_type")
        actual = data.get("actual")
        predicted = data.get("predicted")

        if actual is None or predicted is None:
            return jsonify({
                "success": False,
                "error": "Actual and predicted values are required."
            }), 400

        if task_type == "classification":

            metrics = evaluator.evaluate_classification(
                actual,
                predicted
            )

        elif task_type == "regression":

            metrics = evaluator.evaluate_regression(
                actual,
                predicted
            )

        else:
            return jsonify({
                "success": False,
                "error": "Invalid task type."
            }), 400

        return jsonify({
            "success": True,
            "task_type": task_type,
            "metrics": metrics
        })

    except (ValueError, TypeError) as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400

    except Exception:

        return jsonify({
            "success": False,
            "error": "Model evaluation failed."
        }), 500
