import io
import os
import tempfile
import unittest

import app as nexus_app
import api.routes as api_routes


class TestNexusAPI(unittest.TestCase):

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()

        nexus_app.UPLOAD_FOLDER = self.temp_dir.name
        api_routes.UPLOAD_FOLDER = self.temp_dir.name

        nexus_app.app.config["TESTING"] = True

        self.client = nexus_app.app.test_client()

    def tearDown(self):

        self.temp_dir.cleanup()

    def upload_test_dataset(self):

        csv_data = (
            "Temperature,Vibration,Pressure,Machine\n"
            "65,2.1,100,A\n"
            "70,2.5,105,B\n"
            "75,3.0,110,C\n"
            "80,3.5,115,D\n"
        )

        response = self.client.post(
            "/api/dataset/upload",
            data={
                "file": (
                    io.BytesIO(csv_data.encode()),
                    "test_machine.csv"
                )
            },
            content_type="multipart/form-data"
        )

        self.assertEqual(response.status_code, 200)

        return response.get_json()["filename"]

    def test_health_endpoint(self):

        response = self.client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["success"])

    def test_dataset_upload(self):

        filename = self.upload_test_dataset()

        self.assertTrue(
            os.path.exists(
                os.path.join(self.temp_dir.name, filename)
            )
        )

    def test_dataset_summary(self):

        filename = self.upload_test_dataset()

        response = self.client.get(
            f"/api/dataset/summary?filename={filename}"
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["rows"], 4)

    def test_dataset_preview(self):

        filename = self.upload_test_dataset()

        response = self.client.get(
            f"/api/dataset/preview?filename={filename}"
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["success"])

    def test_dataset_validation(self):

        filename = self.upload_test_dataset()

        response = self.client.post(
            "/api/dataset/validate",
            json={"filename": filename}
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["success"])

    def test_dataset_analysis(self):

        filename = self.upload_test_dataset()

        response = self.client.post(
            "/api/dataset/analyze",
            json={"filename": filename}
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["success"])

    def test_dataset_visualization(self):

        filename = self.upload_test_dataset()

        response = self.client.post(
            "/api/dataset/visualize",
            json={"filename": filename}
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["success"])


if __name__ == "__main__":

    unittest.main()
