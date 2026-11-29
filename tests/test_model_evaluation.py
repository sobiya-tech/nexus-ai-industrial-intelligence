import unittest

from models.model_evaluation import ModelEvaluator


class TestModelEvaluator(unittest.TestCase):

    def setUp(self):
        self.evaluator = ModelEvaluator()

    def test_classification_metrics(self):

        actual = [0, 1, 1, 0, 1]
        predicted = [0, 1, 0, 0, 1]

        result = self.evaluator.evaluate_classification(
            actual,
            predicted
        )

        self.assertIn("accuracy", result)
        self.assertIn("precision", result)
        self.assertIn("recall", result)
        self.assertIn("f1_score", result)
        self.assertIn("confusion_matrix", result)

    def test_regression_metrics(self):

        actual = [100, 200, 300, 400]
        predicted = [110, 190, 310, 390]

        result = self.evaluator.evaluate_regression(
            actual,
            predicted
        )

        self.assertIn("mae", result)
        self.assertIn("mse", result)
        self.assertIn("rmse", result)
        self.assertIn("r2_score", result)

    def test_empty_classification_data(self):

        with self.assertRaises(ValueError):
            self.evaluator.evaluate_classification([], [])

    def test_empty_regression_data(self):

        with self.assertRaises(ValueError):
            self.evaluator.evaluate_regression([], [])


if __name__ == "__main__":
    unittest.main()
