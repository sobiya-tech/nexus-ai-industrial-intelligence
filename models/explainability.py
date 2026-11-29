import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance


class ModelExplainer:

    def __init__(self):

        self.feature_importance = {}
        self.importance_details = {}
        self.explanation_report = {}

    # --------------------------------
    # CALCULATE FEATURE IMPORTANCE
    # --------------------------------

    def explain_model(
        self,
        model,
        X_test,
        y_test,
        scoring=None,
        n_repeats=10
    ):

        if model is None:

            raise ValueError(
                "A trained model is required."
            )

        if not isinstance(X_test, pd.DataFrame):

            raise TypeError(
                "X_test must be a pandas DataFrame."
            )

        if X_test.empty:

            raise ValueError(
                "Test dataset cannot be empty."
            )

        if X_test.columns.duplicated().any():

            raise ValueError(
                "Duplicate feature names are not allowed."
            )

        if y_test is None:

            raise ValueError(
                "Target values are required."
            )

        if len(X_test) != len(y_test):

            raise ValueError(
                "X_test and y_test must have equal lengths."
            )

        if (
            not isinstance(n_repeats, int)
            or isinstance(n_repeats, bool)
            or n_repeats < 1
        ):

            raise ValueError(
                "n_repeats must be a positive integer."
            )

        # --------------------------------
        # PERMUTATION IMPORTANCE
        # --------------------------------

        try:

            results = permutation_importance(

                model,

                X_test,

                y_test,

                n_repeats=n_repeats,

                random_state=42,

                scoring=scoring,

                n_jobs=-1

            )

        except Exception as error:

            raise RuntimeError(
                f"Feature importance calculation failed: {error}"
            ) from error

        # --------------------------------
        # PROCESS IMPORTANCE SCORES
        # --------------------------------

        feature_scores = {}

        importance_details = {}

        for index, feature in enumerate(X_test.columns):

            mean_score = float(
                results.importances_mean[index]
            )

            std_score = float(
                results.importances_std[index]
            )

            if not np.isfinite(mean_score):
                mean_score = 0.0

            if not np.isfinite(std_score):
                std_score = 0.0

            feature_scores[feature] = round(
                mean_score,
                6
            )

            importance_details[feature] = {

                "importance_mean": round(
                    mean_score,
                    6
                ),

                "importance_std": round(
                    std_score,
                    6
                ),

                "impact": (
                    "Positive"
                    if mean_score > 0
                    else "Negative"
                    if mean_score < 0
                    else "Neutral"
                )

            }

        # --------------------------------
        # SORT FEATURES BY IMPORTANCE
        # --------------------------------

        self.feature_importance = dict(

            sorted(
                feature_scores.items(),

                key=lambda item: item[1],

                reverse=True
            )

        )

        self.importance_details = importance_details

        # --------------------------------
        # GENERATE EXPLANATION REPORT
        # --------------------------------

        self.explanation_report = {

            "total_features": len(feature_scores),

            "positive_features": sum(
                1 for score in feature_scores.values()
                if score > 0
            ),

            "negative_features": sum(
                1 for score in feature_scores.values()
                if score < 0
            ),

            "neutral_features": sum(
                1 for score in feature_scores.values()
                if score == 0
            ),

            "top_feature": (
                next(iter(self.feature_importance))
                if self.feature_importance
                else None
            )

        }

        return self.feature_importance

    # --------------------------------
    # GET TOP FEATURES
    # --------------------------------

    def get_top_features(self, limit=5):

        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit < 1
        ):

            raise ValueError(
                "Limit must be a positive integer."
            )

        return dict(

            list(
                self.feature_importance.items()
            )[:limit]

        )

    # --------------------------------
    # GET FEATURE DETAILS
    # --------------------------------

    def get_feature_details(self):

        return self.importance_details.copy()

    # --------------------------------
    # GET EXPLANATION REPORT
    # --------------------------------

    def get_explanation_report(self):

        return self.explanation_report.copy()

    # --------------------------------
    # GENERATE MODEL EXPLANATION
    # --------------------------------

    def generate_explanation(self):

        if not self.feature_importance:

            return {

                "success": False,

                "message": (
                    "No feature importance available. "
                    "Run explain_model() first."
                )

            }

        top_feature = next(
            iter(self.feature_importance)
        )

        top_score = self.feature_importance[
            top_feature
        ]

        if top_score > 0:

            explanation = (

                f"{top_feature} has the highest "
                "positive permutation importance. "
                "Shuffling this feature reduced "
                "the model's evaluation score."

            )

        elif top_score < 0:

            explanation = (

                f"{top_feature} has the highest "
                "importance ranking, but its "
                "permutation importance is negative. "
                "This may indicate that shuffling "
                "the feature improved the evaluation score."

            )

        else:

            explanation = (

                "No positive permutation importance "
                "was detected among the evaluated features."

            )

        return {

            "success": True,

            "most_influential_feature": top_feature,

            "importance_score": top_score,

            "importance_scores": self.feature_importance,

            "feature_details": self.importance_details,

            "report": self.explanation_report,

            "explanation": explanation,

            "method": "Permutation Feature Importance"

        }
