import math
import pandas as pd

from sklearn.base import clone

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    LabelEncoder
)

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier
)

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


class ModelComparison:

    def __init__(self):

        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.label_encoder = LabelEncoder()

    # --------------------------------
    # CREATE PREPROCESSING PIPELINE
    # --------------------------------

    def create_preprocessor(self, X):

        numeric_columns = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical_columns = X.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        transformers = []

        if numeric_columns:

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

            transformers.append((
                "numeric",
                numeric_pipeline,
                numeric_columns
            ))

        if categorical_columns:

            categorical_pipeline = Pipeline(steps=[

                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),

                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore"
                    )
                )

            ])

            transformers.append((
                "categorical",
                categorical_pipeline,
                categorical_columns
            ))

        if not transformers:

            raise ValueError(
                "No usable numeric or categorical features found."
            )

        return ColumnTransformer(
            transformers=transformers
        )

    # --------------------------------
    # COMPARE MACHINE LEARNING MODELS
    # --------------------------------

    def compare(
        self,
        dataframe,
        target_column,
        test_size=0.20
    ):

        if not isinstance(dataframe, pd.DataFrame):

            raise TypeError(
                "Input must be a pandas DataFrame."
            )

        if dataframe.empty:

            raise ValueError(
                "Dataset cannot be empty."
            )

        if not isinstance(target_column, str):

            raise TypeError(
                "Target column must be a string."
            )

        if target_column not in dataframe.columns:

            raise ValueError(
                f"Target column '{target_column}' not found."
            )

        if not isinstance(test_size, (int, float)) or isinstance(test_size, bool):

            raise TypeError(
                "test_size must be a number."
            )

        if not 0 < test_size < 1:

            raise ValueError(
                "test_size must be between 0 and 1."
            )

        # Remove rows with missing target values
        data = dataframe.dropna(
            subset=[target_column]
        ).copy()

        if len(data) < 10:

            raise ValueError(
                "At least 10 valid records are required."
            )

        X = data.drop(
            columns=[target_column]
        )

        if X.empty or X.shape[1] == 0:

            raise ValueError(
                "Dataset must contain input features."
            )

        # Encode target labels
        y = self.label_encoder.fit_transform(
            data[target_column].astype(str)
        )

        number_of_classes = len(
            self.label_encoder.classes_
        )

        if number_of_classes < 2:

            raise ValueError(
                "At least two target classes are required."
            )

        # Validate class distribution
        class_counts = pd.Series(y).value_counts()

        if class_counts.min() < 2:

            raise ValueError(
                "Each target class must contain at least two records."
            )

        # Check train/test split size for stratification
        total_samples = len(y)

        test_samples = math.ceil(
            total_samples * test_size
        )

        train_samples = total_samples - test_samples

        stratify_data = None

        if (
            test_samples >= number_of_classes
            and train_samples >= number_of_classes
            and class_counts.min() >= 2
        ):

            stratify_data = y

        # Split dataset
        X_train, X_test, y_train, y_test = train_test_split(

            X,
            y,

            test_size=test_size,

            random_state=42,

            stratify=stratify_data

        )

        # Create preprocessing pipeline
        preprocessor = self.create_preprocessor(
            X_train
        )

        # --------------------------------
        # DEFINE MACHINE LEARNING MODELS
        # --------------------------------

        models = {

            "Random Forest": RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            ),

            "Extra Trees": ExtraTreesClassifier(
                n_estimators=200,
                max_depth=15,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            ),

            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=3,
                random_state=42
            )

        }

        # --------------------------------
        # ADD XGBOOST IF AVAILABLE
        # --------------------------------

        try:

            from xgboost import XGBClassifier

            xgb_parameters = {

                "n_estimators": 150,
                "max_depth": 5,
                "learning_rate": 0.05,
                "random_state": 42,
                "eval_metric": (
                    "logloss"
                    if number_of_classes == 2
                    else "mlogloss"
                ),
                "n_jobs": -1

            }

            if number_of_classes == 2:

                xgb_parameters["objective"] = "binary:logistic"

            else:

                xgb_parameters["objective"] = "multi:softprob"

                xgb_parameters["num_class"] = number_of_classes

            models["XGBoost"] = XGBClassifier(
                **xgb_parameters
            )

        except ImportError:

            pass

        # --------------------------------
        # TRAIN AND EVALUATE MODELS
        # --------------------------------

        self.results = {}

        self.best_model = None

        self.best_model_name = None

        best_score = -1

        for name, classifier in models.items():

            try:

                pipeline = Pipeline(steps=[

                    (
                        "preprocessor",
                        clone(preprocessor)
                    ),

                    (
                        "classifier",
                        classifier
                    )

                ])

                # Train model
                pipeline.fit(
                    X_train,
                    y_train
                )

                # Generate predictions
                predictions = pipeline.predict(
                    X_test
                )

                # Calculate metrics
                metrics = {

                    "accuracy": round(
                        accuracy_score(
                            y_test,
                            predictions
                        ) * 100,
                        2
                    ),

                    "precision": round(
                        precision_score(
                            y_test,
                            predictions,
                            average="weighted",
                            zero_division=0
                        ) * 100,
                        2
                    ),

                    "recall": round(
                        recall_score(
                            y_test,
                            predictions,
                            average="weighted",
                            zero_division=0
                        ) * 100,
                        2
                    ),

                    "f1_score": round(
                        f1_score(
                            y_test,
                            predictions,
                            average="weighted",
                            zero_division=0
                        ) * 100,
                        2
                    )

                }

                self.results[name] = {

                    **metrics,

                    "status": "success"

                }

                # Select best model using F1 score
                if metrics["f1_score"] > best_score:

                    best_score = metrics["f1_score"]

                    self.best_model = pipeline

                    self.best_model_name = name

            except Exception as error:

                self.results[name] = {

                    "status": "failed",

                    "error": str(error)

                }

        # --------------------------------
        # CHECK MODEL TRAINING RESULTS
        # --------------------------------

        if self.best_model is None:

            raise RuntimeError(
                "All machine learning models failed during training."
            )

        # --------------------------------
        # RETURN COMPARISON RESULTS
        # --------------------------------

        return {

            "results": self.results,

            "best_model": self.best_model_name,

            "best_f1_score": best_score,

            "training_samples": int(len(X_train)),

            "testing_samples": int(len(X_test)),

            "number_of_classes": number_of_classes

        }

    # --------------------------------
    # GET RANKED MODELS
    # --------------------------------

    def get_rankings(self):

        successful_models = [

            {
                "model": name,
                **metrics
            }

            for name, metrics in self.results.items()

            if metrics.get("status") == "success"

        ]

        return sorted(

            successful_models,

            key=lambda item: item["f1_score"],

            reverse=True

        )
