"""
config.py — Central configuration for the project.
All constants, paths, and hyperparameters live here.
"""
import os

# ── Project Paths ─────────────────────────────────────
ROOT_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW      = os.path.join(ROOT_DIR, "data", "raw")
DATA_PROC     = os.path.join(ROOT_DIR, "data", "processed")
MODELS_DIR    = os.path.join(ROOT_DIR, "models")
IMAGES_DIR    = os.path.join(ROOT_DIR, "images", "results")
NOTEBOOKS_DIR = os.path.join(ROOT_DIR, "notebooks")

# ── Dataset ───────────────────────────────────────────
RANDOM_STATE  = 42
TEST_SIZE     = 0.20
TARGET_COL    = "diagnosis"
CLASS_NAMES   = ["Malignant", "Benign"]
CLASS_COLORS  = {"Malignant": "#E63946", "Benign": "#2196F3"}

# ── Model Defaults ────────────────────────────────────
CV_FOLDS      = 5
SCORING       = "roc_auc"

# ── Visualization ─────────────────────────────────────
FIG_DPI       = 150
FIG_SIZE_SM   = (10, 6)
FIG_SIZE_MD   = (14, 8)
FIG_SIZE_LG   = (20, 14)

# ── Logging ───────────────────────────────────────────
LOG_LEVEL     = "INFO"
