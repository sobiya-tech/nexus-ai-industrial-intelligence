import pandas as pd
import numpy as np


class DataAnalyzer:
    """
    NEXUS AI - Dataset Analysis Engine.
    Generates statistical insights and data summaries.
    """

    def analyze(self, dataframe):

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input must be a Pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Dataset is empty.")

        numeric = dataframe.select_dtypes(
            include=np.number
        )

        categorical = dataframe.select_dtypes(
            exclude=np.number
        )

        report = {
            "dataset_overview": {
                "total_rows": int(dataframe.shape[0]),
                "total_columns": int(dataframe.shape[1]),
                "numeric_columns": int(numeric.shape[1]),
                "categorical_columns": int(categorical.shape[1]),
                "memory_usage_mb": round(
                    dataframe.memory_usage(deep=True).sum()
                    / (1024 * 1024), 2
                )
            },
            "numeric_statistics": {},
            "categorical_statistics": {},
            "correlation": {},
            "insights": []
        }

        # Numeric statistics
        if not numeric.empty:

            statistics = numeric.describe().replace(
                [np.inf, -np.inf], np.nan
            )

            report["numeric_statistics"] = (
                statistics.round(3).to_dict()
            )

        # Categorical statistics
        for column in categorical.columns:

            series = dataframe[column].dropna()

            report["categorical_statistics"][str(column)] = {
                "unique_values": int(series.nunique()),
                "most_frequent": (
                    str(series.mode().iloc[0])
                    if not series.mode().empty
                    else None
                ),
                "missing_values": int(
                    dataframe[column].isna().sum()
                )
            }

        # Correlation analysis
        if numeric.shape[1] >= 2:

            correlation = numeric.corr()

            report["correlation"] = (
                correlation.replace(
                    [np.inf, -np.inf], np.nan
                ).fillna(0).round(3).to_dict()
            )

            columns = correlation.columns

            for i in range(len(columns)):

                for j in range(i + 1, len(columns)):

                    value = correlation.iloc[i, j]

                    if pd.notna(value) and abs(value) >= 0.8:

                        report["insights"].append({
                            "type": "strong_correlation",
                            "feature_1": str(columns[i]),
                            "feature_2": str(columns[j]),
                            "correlation": round(float(value), 3)
                        })

        # Missing value insights
        missing = dataframe.isnull().sum()

        for column, count in missing.items():

            if count > 0:

                report["insights"].append({
                    "type": "missing_values",
                    "column": str(column),
                    "count": int(count)
                })

        # Constant column insights
        for column in dataframe.columns:

            if dataframe[column].nunique(dropna=False) <= 1:

                report["insights"].append({
                    "type": "constant_column",
                    "column": str(column)
                })

        return report
