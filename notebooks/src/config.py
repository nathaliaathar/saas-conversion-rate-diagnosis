# Title: Set the project paths and the fixed choices
# Explanation: One place for the data, model, image paths, the seed, and the quarters compared.
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_DIR / "data"

# set the path to your project's data files below
RAW_DATA = DATA_DIR / "opportunities.csv"

# set the path to your project's model files below
MODELS_DIR = PROJECT_DIR / "models"
FINAL_MODEL = MODELS_DIR / "conversion_model.joblib"

# add any other paths you need below
REFERENCES_DIR = PROJECT_DIR / "references"
REPORTS_DIR = PROJECT_DIR / "reports"
IMAGES_DIR = REPORTS_DIR / "images"

RANDOM_STATE = 42

PREVIOUS_QUARTER = "2026-Q1"
CURRENT_QUARTER = "2026-Q2"
TRAIN_QUARTERS = ["2025-Q1", "2025-Q2", "2025-Q3", "2025-Q4"]

# The score is fit on this morning. A deal's label counts only if its horizon closed the day before.
AS_OF = "2026-01-01"
HORIZON_DAYS = 90
