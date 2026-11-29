import os
import uuid
import pandas as pd

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

from api.routes import api
from api.validation import validation_api
from api.analysis import analysis_api
from api.visualization import visualization_api

# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

STATIC_FOLDER = os.path.join(BASE_DIR, "static")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

ALLOWED_EXTENSIONS = {"csv", "xlsx"}
MAX_UPLOAD_SIZE = 16 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(
    __name__,
    static_folder=STATIC_FOLDER
)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE

CORS(app)


# ==========================================
# REGISTER ML API BLUEPRINT
# ==========================================

app.register_blueprint(api)
app.register_blueprint(validation_api)
app.register_blueprint(analysis_api)
app.register_blueprint(visualization_api)

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def get_dataset_path(filename):

    safe_filename = secure_filename(filename)

    if not safe_filename:
        return None

    filepath = os.path.join(
        UPLOAD_FOLDER,
        safe_filename
    )

    if os.path.isfile(filepath):
        return filepath

    return None


def read_dataset(filepath):

    extension = filepath.rsplit(".", 1)[1].lower()

    if extension == "csv":
        return pd.read_csv(filepath)

    if extension == "xlsx":
        return pd.read_excel(filepath)

    raise ValueError("Unsupported dataset format.")


# ==========================================
# DASHBOARD ROUTE
# ==========================================

@app.route("/")
def home():

    return send_from_directory(
        STATIC_FOLDER,
        "index.html"
    )


# ==========================================
# HEALTH CHECK API
# ==========================================

@app.route("/api/health", methods=["GET"])
def health_check():

    return jsonify({
        "success": True,
        "application": "NEXUS AI",
        "version": "1.0.0",
        "status": "Operational"
    })


# ==========================================
# DATASET UPLOAD API
# ==========================================

@app.route("/api/dataset/upload", methods=["POST"])
def upload_dataset():

    if "file" not in request.files:

        return jsonify({
            "success": False,
            "error": "No file provided."
        }), 400

    file = request.files["file"]

    if not file.filename:

        return jsonify({
            "success": False,
            "error": "Please select a file."
        }), 400

    if not allowed_file(file.filename):

        return jsonify({
            "success": False,
            "error": "Only CSV and XLSX files are supported."
        }), 400

    original_name = secure_filename(file.filename)

    unique_name = (
        uuid.uuid4().hex[:12]
        + "_"
        + original_name
    )

    filepath = os.path.join(
        UPLOAD_FOLDER,
        unique_name
    )

    try:

        file.save(filepath)

        dataframe = read_dataset(filepath)

        if dataframe.empty:
            os.remove(filepath)

            return jsonify({
                "success": False,
                "error": "Uploaded dataset is empty."
            }), 400

        return jsonify({
            "success": True,
            "message": "Dataset uploaded successfully.",
            "filename": unique_name,
            "rows": int(dataframe.shape[0]),
            "columns": int(dataframe.shape[1]),
            "column_names": dataframe.columns.tolist()
        })

    except Exception as error:

        if os.path.exists(filepath):
            os.remove(filepath)

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400


# ==========================================
# DATASET SUMMARY API
# ==========================================

@app.route("/api/dataset/summary", methods=["GET"])
def dataset_summary():

    filename = request.args.get("filename")

    if not filename:

        return jsonify({
            "success": False,
            "error": "Filename is required."
        }), 400

    filepath = get_dataset_path(filename)

    if not filepath:

        return jsonify({
            "success": False,
            "error": "Dataset not found."
        }), 404

    try:

        dataframe = read_dataset(filepath)

        return jsonify({
            "success": True,
            "rows": int(dataframe.shape[0]),
            "columns": int(dataframe.shape[1]),
            "missing_values": int(dataframe.isnull().sum().sum()),
            "duplicate_rows": int(dataframe.duplicated().sum()),
            "column_names": dataframe.columns.tolist(),
            "numeric_columns": dataframe.select_dtypes(
                include="number"
            ).columns.tolist(),
            "categorical_columns": dataframe.select_dtypes(
                include=["object", "category"]
            ).columns.tolist()
        })

    except Exception as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400


# ==========================================
# DATASET PREVIEW API
# ==========================================

@app.route("/api/dataset/preview", methods=["GET"])
def dataset_preview():

    filename = request.args.get("filename")

    if not filename:

        return jsonify({
            "success": False,
            "error": "Filename is required."
        }), 400

    filepath = get_dataset_path(filename)

    if not filepath:

        return jsonify({
            "success": False,
            "error": "Dataset not found."
        }), 404

    try:

        dataframe = read_dataset(filepath)

        preview = dataframe.head(10).fillna("").to_dict(
            orient="records"
        )

        return jsonify({
            "success": True,
            "columns": dataframe.columns.tolist(),
            "preview": preview
        })

    except Exception as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400


# ==========================================
# ERROR HANDLERS
# ==========================================

@app.errorhandler(404)
def not_found(error):

    return jsonify({
        "success": False,
        "error": "Requested resource not found."
    }), 404


@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "success": False,
        "error": "File size exceeds the 16 MB limit."
    }), 413


# ==========================================
# APPLICATION ENTRY POINT
# ==========================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
