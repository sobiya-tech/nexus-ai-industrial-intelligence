import pandas as pd

from sklearn.inspection import permutation_importance


class ModelExplainer:

    def __init__(self):

        self.feature_importance = {}

    # --------------------------------
    # CALCULATE FEATURE IMPORTANCE
    # --------------------------------

    def explain_model(
        self,
        model,
        X_test,
        y_test,
        scoring=None
    ):

        if model is None:

            raise ValueError(
                "A trained model is required."
            )

        if not isinstance(X_test, pd.DataFrame):

            raise TypeError(
                "X_test must be a pandas DataFrame."
            )

        if len(X_test) == 0:

            raise ValueError(
                "Test dataset cannot be empty."
            )

        # Calculate permutation importance
        results = permutation_importance(
            model,
            X_test,
            y_test,
            n_repeats=10,
            random_state=42,
            scoring=scoring,
            n_jobs=-1
        )

        importance = results.importances_mean

        # Map importance to feature names
        feature_scores = {}

        for feature, score in zip(
            X_test.columns,
            importance
        ):

            feature_scores[feature] = round(
                float(score),
                6
            )

        # Sort by importance
        self.feature_importance = dict(
            sorted(
                feature_scores.items(),
                key=lambda item: item[1],
                reverse=True
            )
        )

        return self.feature_importance

    # --------------------------------
    # GET TOP FEATURES
    # --------------------------------

    def get_top_features(self, limit=5):

        if limit < 1:

            raise ValueError(
                "Limit must be greater than zero."
            )

        return dict(
            list(
                self.feature_importance.items()
            )[:limit]
        )

    # --------------------------------
    # GENERATE EXPLANATION
    # --------------------------------

    def generate_explanation(self):

        if not self.feature_importance:

            return {
                "message": "No feature importance available."
            }

        top_feature = next(
            iter(self.feature_importance)
        )

        return {
            "most_influential_feature": top_feature,
            "importance_scores": self.feature_importance,
            "explanation": (
                f"{top_feature} has the highest "
                "permutation importance among the "
                "evaluated input features."
            )
        }
