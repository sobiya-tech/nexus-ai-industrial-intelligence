import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.ensemble import RandomForestRegressor

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


class RULPredictionModel:

    def __init__(self):

        self.model = None
        self.metrics = {}

    # --------------------------------
    # TRAIN RUL MODEL
    # --------------------------------

    def train(
        self,
        dataframe,
        target_column="RUL",
        test_size=0.20
    ):

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if target_column not in dataframe.columns:
            raise ValueError(
                f"Target column '{target_column}' not found."
            )

        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1.")

        data = dataframe.dropna(
            subset=[target_column]
        ).copy()

        y = pd.to_numeric(
            data[target_column],
            errors="coerce"
        )

        valid_rows = y.notna()

        data = data.loc[valid_rows].copy()
        y = y.loc[valid_rows]

        if len(data) < 10:
            raise ValueError(
                "Dataset must contain at least 10 valid rows."
            )

        if not np.isfinite(y).all():
            raise ValueError("RUL contains invalid values.")

        if (y < 0).any():
            raise ValueError("RUL values cannot be negative.")

        X = data.drop(columns=[target_column])

        numeric_columns = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical_columns = X.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        if not numeric_columns and not categorical_columns:
            raise ValueError("No usable input features found.")

        numeric_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        categorical_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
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

        self.model = Pipeline(steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=15,
                    random_state=42,
                    n_jobs=-1
                )
            )
        ])

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=42
        )

        self.model.fit(X_train, y_train)

        predictions = self.model.predict(X_test)

        predictions = np.maximum(predictions, 0)

        mse = mean_squared_error(
            y_test,
            predictions
        )

        self.metrics = {
            "mae": round(
                mean_absolute_error(y_test, predictions), 2
            ),

            "rmse": round(
                np.sqrt(mse), 2
            ),

            "r2_score": (
                round(r2_score(y_test, predictions), 4)
                if len(y_test) >= 2 else None
            ),

            "training_samples": int(len(X_train)),
            "testing_samples": int(len(X_test))
        }

        return self.metrics

    # --------------------------------
    # PREDICT REMAINING USEFUL LIFE
    # --------------------------------

    def predict(self, input_data):

        if self.model is None:
            raise ValueError(
                "Train or load the model first."
            )

        if isinstance(input_data, dict):
            input_data = pd.DataFrame([input_data])

        if not isinstance(input_data, pd.DataFrame):
            raise TypeError(
                "Prediction input must be a dictionary or DataFrame."
            )

        if input_data.empty:
            raise ValueError("Prediction input cannot be empty.")

        predictions = self.model.predict(input_data)

        predictions = np.maximum(predictions, 0)

        return predictions.tolist()

    # --------------------------------
    # SAVE MODEL
    # --------------------------------

    def save_model(self, filepath):

        if self.model is None:
            raise ValueError("No trained model available.")

        os.makedirs(
            os.path.dirname(filepath) or ".",
            exist_ok=True
        )

        joblib.dump(self, filepath)

    # --------------------------------
    # LOAD MODEL
    # --------------------------------

    @staticmethod
    def load_model(filepath):

        if not os.path.exists(filepath):
            raise FileNotFoundError(
                "Saved RUL model not found."
            )

        return joblib.load(filepath)
