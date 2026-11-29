"""
NEXUS AI - Centralized Prediction Service

Loads registered machine learning models
and generates predictions for industrial equipment.
"""

import os
import pandas as pd

from models.model_registry import ModelRegistry


class PredictionService:

    def __init__(self, artifact_folder=None):

        if artifact_folder is None:
            base_dir = os.path.dirname(
                os.path.dirname(os.path.abspath(__file__))
            )

            artifact_folder = os.path.join(
                base_dir,
                "models",
                "artifacts"
            )

        self.registry = ModelRegistry(artifact_folder)

    def predict(self, model_name, input_data):

        if not model_name:
            raise ValueError("Model name is required.")

        if isinstance(input_data, dict):
            dataframe = pd.DataFrame([input_data])

        elif isinstance(input_data, list):
            dataframe = pd.DataFrame(input_data)

        elif isinstance(input_data, pd.DataFrame):
            dataframe = input_data.copy()

        else:
            raise TypeError(
                "Input must be a dictionary, list or DataFrame."
            )

        if dataframe.empty:
            raise ValueError(
                "Prediction input cannot be empty."
            )

        model = self.registry.load_model(model_name)

        if model is None:
            raise FileNotFoundError(
                f"Trained model '{model_name}' was not found."
            )

        if not hasattr(model, "predict"):
            raise TypeError(
                "The selected model does not support prediction."
            )

        predictions = model.predict(dataframe)

        if hasattr(predictions, "tolist"):
            predictions = predictions.tolist()

        result = {
            "success": True,
            "model_name": model_name,
            "total_predictions": len(predictions),
            "predictions": predictions
        }

        if hasattr(model, "predict_proba"):
            try:
                probabilities = model.predict_proba(dataframe)

                result["probabilities"] = probabilities.tolist()

            except Exception:
                result["probabilities"] = None

        return result
