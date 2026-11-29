import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    LabelEncoder
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


class FaultClassificationModel:

    def __init__(self):

        self.model = None
        self.label_encoder = LabelEncoder()
        self.metrics = {}

    # --------------------------------
    # TRAIN FAULT CLASSIFICATION MODEL
    # --------------------------------

    def train(
        self,
        dataframe,
        target_column="Fault_Type",
        test_size=0.20
    ):

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if target_column not in dataframe.columns:
            raise ValueError(
                f"Target column '{target_column}' not found."
            )

        if not 0 < test_size < 1:
            raise ValueError(
                "test_size must be between 0 and 1."
            )

        data = dataframe.dropna(
            subset=[target_column]
        ).copy()

        if len(data) < 10:
            raise ValueError(
                "Dataset must contain at least 10 valid rows."
            )

        X = data.drop(columns=[target_column])

        y_values = data[target_column].astype(str)

        if y_values.nunique() < 2:
            raise ValueError(
                "At least two fault classes are required."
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

        self.model = Pipeline(steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=15,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1
                )
            )
        ])

        # Encode target labels
        y = self.label_encoder.fit_transform(y_values)

        class_counts = pd.Series(y).value_counts()

        stratify_data = (
            y if class_counts.min() >= 2 else None
        )

        # Split dataset
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=42,
            stratify=stratify_data
        )

        # Train model
        self.model.fit(X_train, y_train)

        # Generate predictions
        predictions = self.model.predict(X_test)

        # Evaluate model
        self.metrics = {

            "accuracy": round(
                accuracy_score(
                    y_test,
                    predictions
                ) * 100, 2
            ),

            "precision": round(
                precision_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                ) * 100, 2
            ),

            "recall": round(
                recall_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                ) * 100, 2
            ),

            "f1_score": round(
                f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0
                ) * 100, 2
            ),

            "confusion_matrix": confusion_matrix(
                y_test,
                predictions
            ).tolist(),

            "classification_report": classification_report(
                y_test,
                predictions,
                zero_division=0
            ),

            "training_samples": int(len(X_train)),
            "testing_samples": int(len(X_test))

        }

        return self.metrics

    # --------------------------------
    # PREDICT FAULT TYPE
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
                "Input must be a dictionary or DataFrame."
            )

        if input_data.empty:
            raise ValueError(
                "Prediction input cannot be empty."
            )

        predictions = self.model.predict(input_data)

        return self.label_encoder.inverse_transform(
            predictions
        ).tolist()

    # --------------------------------
    # PREDICT CLASS PROBABILITY
    # --------------------------------

    def predict_probability(self, input_data):

        if self.model is None:
            raise ValueError(
                "Model is not trained."
            )

        if isinstance(input_data, dict):
            input_data = pd.DataFrame([input_data])

        if not isinstance(input_data, pd.DataFrame):
            raise TypeError(
                "Input must be a dictionary or DataFrame."
            )

        if input_data.empty:
            raise ValueError(
                "Prediction input cannot be empty."
            )

        probabilities = self.model.predict_proba(input_data)

        return probabilities.tolist()

    # --------------------------------
    # PREDICTION SERVICE COMPATIBILITY
    # --------------------------------

    def predict_proba(self, input_data):

        return self.predict_probability(input_data)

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

        joblib.dump(self, filepath)

    # --------------------------------
    # LOAD MODEL
    # --------------------------------

    @staticmethod
    def load_model(filepath):

        if not os.path.exists(filepath):
            raise FileNotFoundError(
                "Fault classification model not found."
            )

        return joblib.load(filepath)
