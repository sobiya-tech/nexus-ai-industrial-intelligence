import os
import tempfile
import unittest

from models.model_registry import ModelRegistry


class TestModelRegistry(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.registry = ModelRegistry(self.temp_dir.name)

        self.sample_model = {
            "model_type": "test_model",
            "version": 1
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_register_model(self):

        result = self.registry.register_model(
            "test_model",
            self.sample_model,
            {"accuracy": 0.95}
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["model_name"], "test_model")

    def test_load_model(self):

        self.registry.register_model(
            "test_model",
            self.sample_model
        )

        loaded_model = self.registry.load_model("test_model")

        self.assertEqual(loaded_model, self.sample_model)

    def test_list_models(self):

        self.registry.register_model(
            "test_model",
            self.sample_model,
            {"accuracy": 0.95}
        )

        models = self.registry.list_models()

        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["model_name"], "test_model")
        self.assertEqual(models[0]["status"], "available")

    def test_delete_model(self):

        self.registry.register_model(
            "test_model",
            self.sample_model
        )

        result = self.registry.delete_model("test_model")

        self.assertTrue(result)
        self.assertEqual(self.registry.list_models(), [])

    def test_load_unregistered_model(self):

        with self.assertRaises(ValueError):
            self.registry.load_model("unknown_model")

    def test_delete_unregistered_model(self):

        result = self.registry.delete_model("unknown_model")

        self.assertFalse(result)


if __name__ == "__main__":
    unittest.main()
