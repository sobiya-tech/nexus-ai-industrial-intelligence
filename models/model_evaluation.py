"""
NEXUS AI - Model Evaluation Engine

Provides evaluation metrics for classification
and regression machine learning models.
"""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


class ModelEvaluator:

    @staticmethod
    def evaluate_classification(y_true, y_pred):

        if len(y_true) == 0:
            raise ValueError("Evaluation data cannot be empty.")

        if len(y_true) != len(y_pred):
            raise ValueError("Actual and predicted values must match.")

        return {
            "accuracy": float(
                accuracy_score(y_true, y_pred)
            ),

            "precision": float(
                precision_score(
                    y_true,
                    y_pred,
                    average="weighted",
                    zero_division=0
                )
            ),

            "recall": float(
                recall_score(
                    y_true,
                    y_pred,
                    average="weighted",
                    zero_division=0
                )
            ),

            "f1_score": float(
                f1_score(
                    y_true,
                    y_pred,
                    average="weighted",
                    zero_division=0
                )
            ),

            "confusion_matrix": confusion_matrix(
                y_true,
                y_pred
            ).tolist(),

            "classification_report": classification_report(
                y_true,
                y_pred,
                output_dict=True,
                zero_division=0
            )
        }

    @staticmethod
    def evaluate_regression(y_true, y_pred):

        if len(y_true) == 0:
            raise ValueError("Evaluation data cannot be empty.")

        if len(y_true) != len(y_pred):
            raise ValueError("Actual and predicted values must match.")

        mse = mean_squared_error(y_true, y_pred)

        return {
            "mae": float(
                mean_absolute_error(y_true, y_pred)
            ),

            "mse": float(mse),

            "rmse": float(
                np.sqrt(mse)
            ),

            "r2_score": float(
                r2_score(y_true, y_pred)
            )
        }
