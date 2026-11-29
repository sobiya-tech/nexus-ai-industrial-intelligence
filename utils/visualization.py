import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from plotly.utils import PlotlyJSONEncoder
import json


class VisualizationEngine:
    """
    NEXUS AI - Interactive Data Visualization Engine.
    Generates charts from uploaded industrial datasets.
    """

    def generate_visualizations(self, dataframe):

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input must be a Pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("Dataset is empty.")

        charts = {
            "distributions": [],
            "correlation": None,
            "categorical": []
        }

        numeric = dataframe.select_dtypes(
            include=np.number
        )

        categorical = dataframe.select_dtypes(
            exclude=np.number
        )

        # --------------------------------
        # NUMERIC DISTRIBUTION CHARTS
        # --------------------------------

        for column in numeric.columns[:8]:

            values = dataframe[column].replace(
                [np.inf, -np.inf], np.nan
            ).dropna()

            if values.empty:
                continue

            figure = px.histogram(
                x=values,
                nbins=30,
                title=f"{column} Distribution",
                labels={"x": str(column), "y": "Frequency"},
                template="plotly_dark"
            )

            figure.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=35, r=20, t=55, b=35)
            )

            charts["distributions"].append({
                "column": str(column),
                "chart": json.loads(
                    json.dumps(
                        figure,
                        cls=PlotlyJSONEncoder
                    )
                )
            })

        # --------------------------------
        # CORRELATION HEATMAP
        # --------------------------------

        if numeric.shape[1] >= 2:

            correlation = numeric.corr().replace(
                [np.inf, -np.inf], np.nan
            )

            figure = go.Figure(
                data=go.Heatmap(
                    z=correlation.values,
                    x=correlation.columns.astype(str).tolist(),
                    y=correlation.index.astype(str).tolist(),
                    colorscale="Viridis",
                    zmin=-1,
                    zmax=1,
                    colorbar=dict(title="Correlation")
                )
            )

            figure.update_layout(
                title="Feature Correlation Heatmap",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )

            charts["correlation"] = json.loads(
                json.dumps(
                    figure,
                    cls=PlotlyJSONEncoder
                )
            )

        # --------------------------------
        # CATEGORICAL CHARTS
        # --------------------------------

        for column in categorical.columns[:5]:

            counts = (
                dataframe[column]
                .fillna("Missing")
                .astype(str)
                .value_counts()
                .head(10)
            )

            if counts.empty:
                continue

            figure = px.bar(
                x=counts.index,
                y=counts.values,
                title=f"{column} Category Distribution",
                labels={
                    "x": str(column),
                    "y": "Count"
                },
                template="plotly_dark"
            )

            figure.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )

            charts["categorical"].append({
                "column": str(column),
                "chart": json.loads(
                    json.dumps(
                        figure,
                        cls=PlotlyJSONEncoder
                    )
                )
            })

        return charts
