from flask import Blueprint, request, jsonify

from api.routes import load_dataset
from utils.data_analyzer import DataAnalyzer


analysis_api = Blueprint(
    "analysis_api",
    __name__
)


@analysis_api.route(
    "/api/dataset/analyze",
    methods=["POST"]
)
def analyze_dataset():

    try:

        data = request.get_json(silent=True) or {}

        filename = data.get("filename")

        if not filename:

            return jsonify({
                "success": False,
                "error": "Dataset filename is required."
            }), 400

        # Load dataset
        dataframe = load_dataset(filename)

        # Perform analysis
        analyzer = DataAnalyzer()

        report = analyzer.analyze(dataframe)

        return jsonify({
            "success": True,
            "message": "Dataset analysis completed successfully.",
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
