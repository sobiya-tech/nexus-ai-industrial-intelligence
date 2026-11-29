import os
import json
import joblib
from datetime import datetime


class ModelRegistry:

    def __init__(self, model_directory="models/artifacts"):

        self.model_directory = model_directory

        os.makedirs(
            self.model_directory,
            exist_ok=True
        )

        self.metadata_file = os.path.join(
            self.model_directory,
            "registry.json"
        )

        if not os.path.exists(self.metadata_file):

            self._save_metadata({})

    # --------------------------------
    # METADATA MANAGEMENT
    # --------------------------------

    def _load_metadata(self):

        try:

            with open(
                self.metadata_file,
                "r",
                encoding="utf-8"
            ) as file:

                return json.load(file)

        except (FileNotFoundError, json.JSONDecodeError):

            return {}

    def _save_metadata(self, metadata):

        with open(
            self.metadata_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4
            )

    # --------------------------------
    # SAVE TRAINED MODEL
    # --------------------------------

    def register_model(
        self,
        model_name,
        model_object,
        metrics=None
    ):

        if not model_name:

            raise ValueError(
                "Model name is required."
            )

        safe_name = "".join(
            character
            for character in model_name
            if character.isalnum() or character in "_-"
        )

        if not safe_name:

            raise ValueError(
                "Invalid model name."
            )

        filename = safe_name + ".joblib"

        filepath = os.path.join(
            self.model_directory,
            filename
        )

        joblib.dump(
            model_object,
            filepath
        )

        metadata = self._load_metadata()

        metadata[safe_name] = {

            "filename": filename,

            "metrics": metrics or {},

            "created_at": datetime.now().isoformat(),

            "status": "registered"

        }

        self._save_metadata(metadata)

        return {
            "success": True,
            "model_name": safe_name,
            "filename": filename,
            "message": "Model registered successfully."
        }

    # --------------------------------
    # LOAD MODEL
    # --------------------------------

    def load_model(self, model_name):

        safe_name = "".join(
            character
            for character in model_name
            if character.isalnum() or character in "_-"
        )

        metadata = self._load_metadata()

        if safe_name not in metadata:

            raise ValueError(
                "Model is not registered."
            )

        filename = metadata[safe_name]["filename"]

        filepath = os.path.join(
            self.model_directory,
            filename
        )

        if not os.path.isfile(filepath):

            raise FileNotFoundError(
                "Model artifact not found."
            )

        return joblib.load(filepath)

    # --------------------------------
    # LIST REGISTERED MODELS
    # --------------------------------

    def list_models(self):

        metadata = self._load_metadata()

        models = []

        for name, details in metadata.items():

            filepath = os.path.join(
                self.model_directory,
                details["filename"]
            )

            models.append({

                "model_name": name,

                "metrics": details.get("metrics", {}),

                "created_at": details.get("created_at"),

                "status": (
                    "available"
                    if os.path.isfile(filepath)
                    else "missing"
                )

            })

        return models

    # --------------------------------
    # DELETE MODEL
    # --------------------------------

    def delete_model(self, model_name):

        metadata = self._load_metadata()

        if model_name not in metadata:

            return False

        filename = metadata[model_name]["filename"]

        filepath = os.path.join(
            self.model_directory,
            filename
        )

        if os.path.isfile(filepath):

            os.remove(filepath)

        del metadata[model_name]

        self._save_metadata(metadata)

        return True
