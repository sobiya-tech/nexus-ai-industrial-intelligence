import os
from datetime import datetime, timezone

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename

# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

ALLOWED_EXTENSIONS = {"csv", "xlsx"}
MAX_FILE_SIZE = 16 * 1024 * 1024

app = Flask(__name__)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def load_dataset(filepath):
    extension = filepath.rsplit(".", 1)[1].lower()

    if extension == "csv":
        return pd.read_csv(filepath)

    return pd.read_excel(filepath)


# --------------------------------------------------
# HOME ROUTE
# --------------------------------------------------

@app.route("/")
def home():
    return jsonify({
        "application": "NEXUS AI",
        "description": "Industrial Intelligence Platform",
        "version": "1.0.0",
        "status": "running",
        "message": "NEXUS AI backend is operational."
    })


# --------------------------------------------------
# SYSTEM HEALTH API
# --------------------------------------------------

@app.route("/api/health", methods=["GET"])
def system_health():
    return jsonify({
        "success": True,
        "system": "NEXUS AI",
        "status": "operational",
        "timestamp": datetime.now(timezone.utc).isoformat()
    })


# --------------------------------------------------
# DATASET UPLOAD API
# --------------------------------------------------

@app.route("/api/dataset/upload", methods=["POST"])
def upload_dataset():

    if "file" not in request.files:
        return jsonify({
            "success": False,
            "error": "No file provided."
        }), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({
            "success": False,
            "error": "Please select a file."
        }), 400

    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "error": "Only CSV and XLSX files are supported."
        }), 400

    filename = secure_filename(file.filename)

    if not filename:
        return jsonify({
            "success": False,
            "error": "Invalid filename."
        }), 400

    filepath = os.path.join(UPLOAD_FOLDER, filename)

    try:
        file.save(filepath)

        df = load_dataset(filepath)

        if df.empty:
            os.remove(filepath)
            return jsonify({
                "success": False,
                "error": "The uploaded dataset is empty."
            }), 400

        return jsonify({
            "success": True,
            "message": "Dataset uploaded successfully.",
            "filename": filename,
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": df.columns.tolist()
        })

    except Exception:
        if os.path.exists(filepath):
            os.remove(filepath)

        return jsonify({
            "success": False,
            "error": "Unable to process the dataset."
        }), 400


# --------------------------------------------------
# DATASET SUMMARY API
# --------------------------------------------------

@app.route("/api/dataset/summary", methods=["GET"])
def dataset_summary():

    filename = request.args.get("filename", "")

    if not filename or secure_filename(filename) != filename:
        return jsonify({
            "success": False,
            "error": "Valid filename is required."
        }), 400

    filepath = os.path.join(UPLOAD_FOLDER, filename)

    if not os.path.isfile(filepath):
        return jsonify({
            "success": False,
            "error": "Dataset not found."
        }), 404

    try:
        df = load_dataset(filepath)

        return jsonify({
            "success": True,
            "filename": filename,
            "total_records": int(len(df)),
            "total_features": int(len(df.columns)),
            "missing_values": int(df.isnull().sum().sum()),
            "duplicate_records": int(df.duplicated().sum()),
            "columns": df.columns.tolist(),
            "numeric_columns": df.select_dtypes(
                include="number"
            ).columns.tolist()
        })

    except Exception:
        return jsonify({
            "success": False,
            "error": "Unable to analyse dataset."
        }), 400


# --------------------------------------------------
# DATASET PREVIEW API
# --------------------------------------------------

@app.route("/api/dataset/preview", methods=["GET"])
def dataset_preview():

    filename = request.args.get("filename", "")

    if not filename or secure_filename(filename) != filename:
        return jsonify({
            "success": False,
            "error": "Valid filename is required."
        }), 400

    filepath = os.path.join(UPLOAD_FOLDER, filename)

    if not os.path.isfile(filepath):
        return jsonify({
            "success": False,
            "error": "Dataset not found."
        }), 404

    try:
        df = load_dataset(filepath)
        preview = df.head(10).fillna("").to_dict(orient="records")

        return jsonify({
            "success": True,
            "columns": df.columns.tolist(),
            "preview": preview
        })

    except Exception:
        return jsonify({
            "success": False,
            "error": "Unable to preview dataset."
        }), 400


# --------------------------------------------------
# ERROR HANDLERS
# --------------------------------------------------

@app.errorhandler(404)
def page_not_found(error):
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


# --------------------------------------------------
# APPLICATION STARTUP
# --------------------------------------------------

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
          )
