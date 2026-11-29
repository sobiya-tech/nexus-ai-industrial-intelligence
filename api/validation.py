from flask import Blueprint, request, jsonify

from api.routes import load_dataset
from utils.data_validator import DataValidator


validation_api = Blueprint(
    "validation_api",
    __name__
)


@validation_api.route(
    "/api/dataset/validate",
    methods=["POST"]
)
def validate_dataset():

    try:

        data = request.get_json(silent=True) or {}

        filename = data.get("filename")

        if not filename:

            return jsonify({
                "success": False,
                "error": "Dataset filename is required."
            }), 400

        # Load uploaded dataset
        dataframe = load_dataset(filename)

        # Validate dataset
        validator = DataValidator()

        report = validator.validate(dataframe)

        return jsonify({
            "success": True,
            "message": "Dataset validation completed.",
            "report": report
        })

    except FileNotFoundError as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 404

    except Exception as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400
