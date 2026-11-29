import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split


class DataPreprocessor:

    def __init__(self):

        self.preprocessor = None
        self.numeric_columns = []
        self.categorical_columns = []

    # Identify column types
    def identify_columns(self, dataframe):

        self.numeric_columns = dataframe.select_dtypes(
            include=["number"]
        ).columns.tolist()

        self.categorical_columns = dataframe.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        return {
            "numeric": self.numeric_columns,
            "categorical": self.categorical_columns
        }

    # Build preprocessing pipeline
    def build_pipeline(self):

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

        if self.numeric_columns:

            transformers.append((
                "numeric",
                numeric_pipeline,
                self.numeric_columns
            ))

        if self.categorical_columns:

            transformers.append((
                "categorical",
                categorical_pipeline,
                self.categorical_columns
            ))

        self.preprocessor = ColumnTransformer(
            transformers=transformers
        )

        return self.preprocessor

    # Fit and transform dataset
    def fit_transform(self, dataframe):

        self.identify_columns(dataframe)

        self.build_pipeline()

        return self.preprocessor.fit_transform(
            dataframe
        )

    # Transform new data using fitted pipeline
    def transform(self, dataframe):

        if self.preprocessor is None:

            raise ValueError(
                "Preprocessor has not been fitted."
            )

        return self.preprocessor.transform(dataframe)


# Split dataset into training and testing data
def split_dataset(
    X,
    y,
    test_size=0.20,
    random_state=42
):

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )
