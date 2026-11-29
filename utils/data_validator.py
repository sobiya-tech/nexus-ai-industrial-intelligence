import pandas as pd
import numpy as np


class DataValidator:
    """
    NEXUS AI Dataset Validation Engine.
    Checks dataset quality and identifies potential issues.
    """

    def validate(self, dataframe):

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input must be a Pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Dataset is empty.")

        report = {
            "is_valid": True,
            "total_rows": int(dataframe.shape[0]),
            "total_columns": int(dataframe.shape[1]),
            "missing_values": {},
            "duplicate_rows": int(dataframe.duplicated().sum()),
            "constant_columns": [],
            "infinite_values": {},
            "issues": [],
            "warnings": [],
            "data_quality_score": 100
        }

        # Check duplicate column names
        if dataframe.columns.duplicated().any():

            duplicates = dataframe.columns[
                dataframe.columns.duplicated()
            ].tolist()

            report["issues"].append({
                "type": "duplicate_columns",
                "details": [str(col) for col in duplicates]
            })

        # Check missing values
        missing = dataframe.isnull().sum()

        for column, count in missing.items():

            if count > 0:

                report["missing_values"][str(column)] = int(count)

        # Check duplicate rows
        if report["duplicate_rows"] > 0:

            report["warnings"].append(
                f"{report['duplicate_rows']} duplicate rows detected."
            )

        # Check constant columns
        for column in dataframe.columns:

            if dataframe[column].nunique(dropna=False) <= 1:

                report["constant_columns"].append(str(column))

        # Check infinite numeric values
        numeric_data = dataframe.select_dtypes(include=np.number)

        for column in numeric_data.columns:

            infinite_count = int(
                np.isinf(numeric_data[column]).sum()
            )

            if infinite_count > 0:

                report["infinite_values"][str(column)] = infinite_count

        # Generate warnings
        if report["missing_values"]:

            report["warnings"].append(
                "Missing values detected. Data preprocessing may be required."
            )

        if report["constant_columns"]:

            report["warnings"].append(
                "Constant columns detected. Consider removing them."
            )

        if report["infinite_values"]:

            report["issues"].append({
                "type": "infinite_values",
                "details": report["infinite_values"]
            })

        # Calculate quality score
        total_cells = dataframe.shape[0] * dataframe.shape[1]

        missing_count = int(dataframe.isnull().sum().sum())

        infinite_count = sum(
            report["infinite_values"].values()
        )

        duplicate_count = report["duplicate_rows"]

        score = 100

        if total_cells > 0:

            score -= (
                (missing_count + infinite_count)
                / total_cells
            ) * 100

        if dataframe.shape[0] > 0:

            score -= (
                duplicate_count / dataframe.shape[0]
            ) * 20

        score -= len(report["constant_columns"]) * 5
        score -= len(report["issues"]) * 10

        report["data_quality_score"] = round(
            max(0, min(100, score)), 2
        )

        report["is_valid"] = len(report["issues"]) == 0

        return report
