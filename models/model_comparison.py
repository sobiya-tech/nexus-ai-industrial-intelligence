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
    # PREPROCESSING PIPELINE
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
                    OneHotEncoder(handle_unknown="ignore")
                )

            ])

            transformers.append((
                "categorical",
                categorical_pipeline,
                categorical_columns
            ))

        if not transformers:

            raise ValueError(
                "No usable input features found."
            )

        return ColumnTransformer(
            transformers=transformers
        )

    # --------------------------------
    # COMPARE ML MODELS
    # --------------------------------

    def compare(
        self,
        dataframe,
        target_column,
        test_size=0.20
    ):

        if target_column not in dataframe.columns:

            raise ValueError(
                "Target column not found."
            )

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

        y = self.label_encoder.fit_transform(
            data[target_column].astype(str)
        )

        if len(set(y)) < 2:

            raise ValueError(
                "At least two target classes are required."
            )

        class_counts = pd.Series(y).value_counts()

        stratify_data = (
            y if class_counts.min() >= 2 else None
        )

        X_train, X_test, y_train, y_test = train_test_split(

            X,
            y,

            test_size=test_size,

            random_state=42,

            stratify=stratify_data

        )

        preprocessor = self.create_preprocessor(X)

        models = {

            "Random Forest": RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            ),

            "Extra Trees": ExtraTreesClassifier(
                n_estimators=200,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            ),

            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=100,
                random_state=42
            )

        }

        # Add XGBoost when available
        try:

            from xgboost import XGBClassifier

            models["XGBoost"] = XGBClassifier(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.05,
                random_state=42,
                eval_metric="logloss",
                n_jobs=-1
            )

        except ImportError:

            pass

        self.results = {}

        self.best_model = None
        self.best_model_name = None

        best_score = -1

        for name, classifier in models.items():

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

            pipeline.fit(
                X_train,
                y_train
            )

            predictions = pipeline.predict(
                X_test
            )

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

            self.results[name] = metrics

            if metrics["f1_score"] > best_score:

                best_score = metrics["f1_score"]

                self.best_model = pipeline

                self.best_model_name = name

        return {
            "results": self.results,
            "best_model": self.best_model_name,
            "best_f1_score": best_score
        }

    # --------------------------------
    # GET RANKED MODELS
    # --------------------------------

    def get_rankings(self):

        return sorted(
            [
                {
                    "model": name,
                    **metrics
                }

                for name, metrics in self.results.items()
            ],

            key=lambda item: item["f1_score"],

            reverse=True
      )
