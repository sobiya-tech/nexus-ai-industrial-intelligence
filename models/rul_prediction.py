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

        if target_column not in dataframe.columns:

            raise ValueError(
                f"Target column '{target_column}' not found."
            )

        data = dataframe.dropna(
            subset=[target_column]
        ).copy()

        if len(data) < 10:

            raise ValueError(
                "Dataset must contain at least 10 valid rows."
            )

        X = data.drop(
            columns=[target_column]
        )

        y = pd.to_numeric(
            data[target_column],
            errors="coerce"
        )

        valid_rows = y.notna()

        X = X.loc[valid_rows]
        y = y.loc[valid_rows]

        if len(X) < 10:

            raise ValueError(
                "Not enough valid numerical RUL values."
            )

        if not np.isfinite(y).all():

            raise ValueError(
                "RUL target contains invalid values."
            )

        numeric_columns = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical_columns = X.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        if not numeric_columns and not categorical_columns:

            raise ValueError(
                "No usable input features found."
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

        # Regression pipeline
        self.model = Pipeline(steps=[

            (
                "preprocessor",
                preprocessor
            ),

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

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(

            X,
            y,

            test_size=test_size,

            random_state=42

        )

        # Train
        self.model.fit(
            X_train,
            y_train
        )

        # Predict
        predictions = self.model.predict(
            X_test
        )

        predictions = np.maximum(
            predictions,
            0
        )

        # Evaluation
        self.metrics = {

            "mae": round(
                mean_absolute_error(
                    y_test,
                    predictions
                ), 2
            ),

            "rmse": round(
                np.sqrt(
                    mean_squared_error(
                        y_test,
                        predictions
                    )
                ), 2
            ),

            "r2_score": round(
                r2_score(
                    y_test,
                    predictions
                ), 4
            ),

            "training_samples": int(
                len(X_train)
            ),

            "testing_samples": int(
                len(X_test)
            )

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

            input_data = pd.DataFrame(
                [input_data]
            )

        predictions = self.model.predict(
            input_data
        )

        predictions = np.maximum(
            predictions,
            0
        )

        return predictions.tolist()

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
                "Saved RUL model not found."
            )

        return joblib.load(filepath)
