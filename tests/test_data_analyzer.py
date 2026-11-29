import unittest
import pandas as pd

from utils.data_analyzer import DataAnalyzer


class TestDataAnalyzer(unittest.TestCase):

    def setUp(self):
        self.analyzer = DataAnalyzer()

    def test_dataset_overview(self):

        dataframe = pd.DataFrame({
            "Temperature": [65, 70, 75],
            "Vibration": [2.1, 2.5, 3.0],
            "Machine": ["A", "B", "C"]
        })

        result = self.analyzer.analyze(dataframe)

        overview = result["dataset_overview"]

        self.assertEqual(overview["total_rows"], 3)
        self.assertEqual(overview["total_columns"], 3)
        self.assertEqual(overview["numeric_columns"], 2)
        self.assertEqual(overview["categorical_columns"], 1)

    def test_numeric_statistics(self):

        dataframe = pd.DataFrame({
            "Temperature": [60, 70, 80],
            "Pressure": [100, 110, 120]
        })

        result = self.analyzer.analyze(dataframe)

        self.assertIn(
            "Temperature",
            result["numeric_statistics"]
        )

    def test_correlation_analysis(self):

        dataframe = pd.DataFrame({
            "Temperature": [10, 20, 30, 40],
            "Pressure": [20, 40, 60, 80]
        })

        result = self.analyzer.analyze(dataframe)

        self.assertIn(
            "Temperature",
            result["correlation"]
        )

    def test_missing_value_insights(self):

        dataframe = pd.DataFrame({
            "Temperature": [60, None, 80],
            "Pressure": [100, 110, 120]
        })

        result = self.analyzer.analyze(dataframe)

        self.assertTrue(
            any(
                item["type"] == "missing_values"
                for item in result["insights"]
            )
        )

    def test_empty_dataset(self):

        dataframe = pd.DataFrame()

        with self.assertRaises(ValueError):
            self.analyzer.analyze(dataframe)


if __name__ == "__main__":
    unittest.main()
