import unittest
import pandas as pd

from utils.data_validator import DataValidator


class TestDataValidator(unittest.TestCase):

    def setUp(self):

        self.validator = DataValidator()

    def test_valid_dataset(self):

        dataframe = pd.DataFrame({
            "Temperature": [65, 70, 75],
            "Vibration": [2.1, 2.5, 3.0],
            "Pressure": [100, 105, 110]
        })

        result = self.validator.validate(dataframe)

        self.assertTrue(result["is_valid"])
        self.assertEqual(result["total_rows"], 3)
        self.assertEqual(result["total_columns"], 3)

    def test_missing_values(self):

        dataframe = pd.DataFrame({
            "Temperature": [65, None, 75],
            "Vibration": [2.1, 2.5, 3.0]
        })

        result = self.validator.validate(dataframe)

        self.assertIn(
            "Temperature",
            result["missing_values"]
        )

    def test_duplicate_rows(self):

        dataframe = pd.DataFrame({
            "Temperature": [65, 65, 75],
            "Vibration": [2.1, 2.1, 3.0]
        })

        result = self.validator.validate(dataframe)

        self.assertEqual(result["duplicate_rows"], 1)

    def test_empty_dataset(self):

        dataframe = pd.DataFrame()

        with self.assertRaises(ValueError):

            self.validator.validate(dataframe)

    def test_quality_score(self):

        dataframe = pd.DataFrame({
            "Temperature": [65, 70, 75],
            "Vibration": [2.1, 2.5, 3.0]
        })

        result = self.validator.validate(dataframe)

        self.assertGreaterEqual(
            result["data_quality_score"], 0
        )

        self.assertLessEqual(
            result["data_quality_score"], 100
        )


if __name__ == "__main__":

    unittest.main()
