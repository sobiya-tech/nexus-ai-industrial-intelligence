import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.ensemble import IsolationForest


class AnomalyDetectionModel:

    def __init__(self):

        self.model = None
        self.contamination = 0.05
        self.metrics = {}

    # --------------------------------
    # TRAIN ANOMALY DETECTION MODEL
    # --------------------------------

    def train(
        self,
        dataframe,
        contamination=0.05
    ):

        if not isinstance(dataframe, pd.DataFrame):

            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if len(dataframe) < 10:

            raise ValueError(
                "Dataset must contain at least 10 rows."
            )

        if not 0 < contamination < 0.5:

            raise ValueError(
                "Contamination must be between 0 and 0.5."
            )

        data = dataframe.copy()

        # Remove completely empty columns
        data = data.dropna(
            axis=1,
            how="all"
        )

        numeric_columns = data.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical_columns = data.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        if not numeric_columns and not categorical_columns:

            raise ValueError(
                "No usable features found in dataset."
            )

        # Numerical preprocessing
        numeric_pipeline = Pipeline(steps=[

            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "scaler",
                StandardScaler()
            )

        ])

        # Categorical preprocessing
        categorical_pipeline = Pipeline(steps=[

            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),

            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )

        ])

        transformers = []

        if numeric_columns:

            transformers.append((
                "numeric",
                numeric_pipeline,
                numeric_columns
            ))

        if categorical_columns:

            transformers.append((
                "categorical",
                categorical_pipeline,
                categorical_columns
            ))

        preprocessor = ColumnTransformer(
            transformers=transformers
        )

        # Anomaly detection pipeline
        self.model = Pipeline(steps=[

            (
                "preprocessor",
                preprocessor
            ),

            (
                "detector",
                IsolationForest(
                    n_estimators=200,
                    contamination=contamination,
                    random_state=42,
                    n_jobs=-1
                )
            )

        ])

        # Train model
        self.model.fit(data)

        self.contamination = contamination

        predictions = self.model.predict(data)

        normal_count = int(
            (predictions == 1).sum()
        )

        anomaly_count = int(
            (predictions == -1).sum()
        )

        self.metrics = {

            "total_records": int(len(data)),

            "normal_records": normal_count,

            "anomaly_records": anomaly_count,

            "anomaly_percentage": round(
                anomaly_count / len(data) * 100,
                2
            )

        }

        return self.metrics

    # --------------------------------
    # DETECT ANOMALIES
    # --------------------------------

    def predict(self, input_data):

        if self.model is None:

            raise ValueError(
                "Train or load the model first."
            )

        if isinstance(input_data, dict):

            input_data = pd.DataFrame(
                [input_data]
            )

        predictions = self.model.predict(
            input_data
        )

        results = []

        for prediction in predictions:

            results.append(
                "Anomaly"
                if prediction == -1
                else "Normal"
            )

        return results

    # --------------------------------
    # ANOMALY SCORES
    # --------------------------------

    def anomaly_scores(self, input_data):

        if self.model is None:

            raise ValueError(
                "Model is not trained."
            )

        if isinstance(input_data, dict):

            input_data = pd.DataFrame(
                [input_data]
            )

        scores = self.model.decision_function(
            input_data
        )

        return scores.tolist()

    # --------------------------------
    # SAVE MODEL
    # --------------------------------

    def save_model(self, filepath):

        if self.model is None:

            raise ValueError(
                "No trained model available."
            )

        os.makedirs(
            os.path.dirname(filepath) or ".",
            exist_ok=True
        )

        joblib.dump(
            self,
            filepath
        )

    # --------------------------------
    # LOAD MODEL
    # --------------------------------

    @staticmethod
    def load_model(filepath):

        if not os.path.exists(filepath):

            raise FileNotFoundError(
                "Anomaly detection model not found."
            )

        return joblib.load(filepath)
