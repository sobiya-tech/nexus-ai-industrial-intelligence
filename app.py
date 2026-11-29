import os
import uuid
import pandas as pd

from flask import (
    Flask,
    jsonify,
    request,
    send_from_directory
)

from flask_cors import CORS
from werkzeug.utils import secure_filename


# -----------------------------------------
# APPLICATION CONFIGURATION
# -----------------------------------------

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

STATIC_FOLDER = os.path.join(BASE_DIR, "static")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

ALLOWED_EXTENSIONS = {"csv", "xlsx"}

MAX_FILE_SIZE = 16 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


app = Flask(__name__)

CORS(app)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE


# -----------------------------------------
# HELPER FUNCTIONS
# -----------------------------------------

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def read_dataset(filepath):

    extension = filepath.rsplit(".", 1)[1].lower()

    if extension == "csv":
        return pd.read_csv(filepath)

    elif extension == "xlsx":
        return pd.read_excel(filepath)

    else:
        raise ValueError("Unsupported file format")


def get_dataset_path(filename):

    safe_name = secure_filename(filename)

    if not safe_name:
        return None

    filepath = os.path.join(UPLOAD_FOLDER, safe_name)

    if not os.path.isfile(filepath):
        return None

    return filepath


# -----------------------------------------
# HOME ROUTE
# -----------------------------------------

@app.route("/")
def home():

    return send_from_directory(
        STATIC_FOLDER,
        "index.html"
    )


# -----------------------------------------
# HEALTH CHECK API
# -----------------------------------------

@app.route("/api/health", methods=["GET"])
def health_check():

    return jsonify({
        "success": True,
        "project": "NEXUS AI",
        "status": "online",
        "message": "NEXUS AI backend is running successfully."
    })


# -----------------------------------------
# DATASET UPLOAD API
# -----------------------------------------

@app.route("/api/dataset/upload", methods=["POST"])
def upload_dataset():

    if "file" not in request.files:

        return jsonify({
            "success": False,
            "error": "No file was selected."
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

    original_name = secure_filename(file.filename)

    extension = original_name.rsplit(".", 1)[1].lower()

    unique_name = (
        f"{uuid.uuid4().hex}_{original_name}"
    )

    filepath = os.path.join(
        UPLOAD_FOLDER,
        unique_name
    )

    try:

        file.save(filepath)

        dataframe = read_dataset(filepath)

        return jsonify({
            "success": True,
            "message": "Dataset uploaded successfully.",
            "filename": unique_name,
            "original_filename": original_name,
            "rows": int(dataframe.shape[0]),
            "columns": int(dataframe.shape[1]),
            "file_type": extension.upper()
        })

    except Exception as error:

        if os.path.exists(filepath):
            os.remove(filepath)

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400


# -----------------------------------------
# DATASET SUMMARY API
# -----------------------------------------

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

        numeric_columns = dataframe.select_dtypes(
            include=["number"]
        )

        summary = {
            "rows": int(dataframe.shape[0]),
            "columns": int(dataframe.shape[1]),
            "column_names": dataframe.columns.tolist(),
            "missing_values": int(
                dataframe.isnull().sum().sum()
            ),
            "duplicate_rows": int(
                dataframe.duplicated().sum()
            ),
            "numeric_columns": numeric_columns.columns.tolist(),
            "categorical_columns": dataframe.select_dtypes(
                include=["object", "category"]
            ).columns.tolist()
        }

        return jsonify({
            "success": True,
            "summary": summary
        })

    except Exception as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400


# -----------------------------------------
# DATASET PREVIEW API
# -----------------------------------------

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

        dataframe = dataframe.head(10)

        dataframe = dataframe.astype(object).where(
            pd.notnull(dataframe),
            None
        )

        return jsonify({
            "success": True,
            "columns": dataframe.columns.tolist(),
            "data": dataframe.to_dict(orient="records")
        })

    except Exception as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400


# -----------------------------------------
# ERROR HANDLERS
# -----------------------------------------

@app.errorhandler(404)
def page_not_found(error):

    return jsonify({
        "success": False,
        "error": "Requested resource was not found."
    }), 404


@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "success": False,
        "error": "File size exceeds the 16 MB limit."
    }), 413


# -----------------------------------------
# APPLICATION START
# -----------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
        )
