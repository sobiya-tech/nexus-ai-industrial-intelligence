import os

# =====================================
# NEXUS AI CONFIGURATION
# =====================================

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Project directories
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

# Create directories automatically
for directory in [
    DATA_DIR,
    UPLOAD_DIR,
    MODEL_DIR,
    REPORT_DIR
]:
    os.makedirs(directory, exist_ok=True)


# =====================================
# APPLICATION SETTINGS
# =====================================

PROJECT_NAME = "NEXUS AI"

PROJECT_VERSION = "1.0.0"

MAX_UPLOAD_SIZE = 16 * 1024 * 1024

ALLOWED_EXTENSIONS = {"csv", "xlsx"}


# =====================================
# MACHINE LEARNING SETTINGS
# =====================================

RANDOM_STATE = 42

TEST_SIZE = 0.20

MODEL_NAMES = [
    "Random Forest",
    "XGBoost",
    "Decision Tree",
    "Logistic Regression"
]


# =====================================
# DATABASE SETTINGS
# =====================================

DATABASE_PATH = os.path.join(
    BASE_DIR,
    "nexus_ai.db"
)
