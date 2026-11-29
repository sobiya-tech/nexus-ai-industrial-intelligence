from flask import Blueprint, request, jsonify

from api.routes import load_dataset
from utils.visualization import VisualizationEngine


visualization_api = Blueprint(
    "visualization_api",
    __name__
)


@visualization_api.route(
    "/api/dataset/visualize",
    methods=["POST"]
)
def visualize_dataset():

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

        # Generate visualizations
        engine = VisualizationEngine()

        charts = engine.generate_visualizations(
            dataframe
        )

        return jsonify({
            "success": True,
            "message": "Visualizations generated successfully.",
            "charts": charts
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
