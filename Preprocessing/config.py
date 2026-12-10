from pathlib import Path

# Expected project structure:
# project_root/
#   raw/
#   Preprocessing/
#     config.py
#
# The project root is detected automatically from this file's location.
PREPROCESSING_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PREPROCESSING_DIR.parent
RAW_DIR = PROJECT_DIR / "raw"
CLEANED_DIR = PROJECT_DIR / "cleaned_v2"
SPLIT_DIR = PROJECT_DIR / "dataset_split"
REPORTS_DIR = PREPROCESSING_DIR / "reports"
REVIEW_DIR = PREPROCESSING_DIR / "review_outputs"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
PHASH_THRESHOLD = 4

REPORTS_DIR.mkdir(exist_ok=True)
REVIEW_DIR.mkdir(exist_ok=True)
