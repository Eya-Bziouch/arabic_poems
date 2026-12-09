"""Central configuration: paths, source URLs, label mapping, colours."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_EXTERNAL = ROOT / "data" / "external"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
FIG_COLLECTION = ROOT / "reports" / "figures" / "01_collection"
FIG_UNDERSTANDING = ROOT / "reports" / "figures" / "02_understanding"
FIG_PREPARATION = ROOT / "reports" / "figures" / "03_preparation"
REPORTS = ROOT / "reports"
DATA_FEATURES = DATA_PROCESSED / "features"
FIG_FEATURES = REPORTS / "figures" / "04_feature_engineering"
FIG_MODELING = REPORTS / "figures" / "05_modeling"
FIG_EVALUATION = REPORTS / "figures" / "06_evaluation"
MODELS = ROOT / "models"
MODEL_PATH = MODELS / "emotion_model.joblib"

for _p in (DATA_RAW, DATA_EXTERNAL, DATA_INTERIM, DATA_PROCESSED,
           FIG_COLLECTION, FIG_UNDERSTANDING, FIG_PREPARATION,
           DATA_FEATURES, FIG_FEATURES, FIG_MODELING, FIG_EVALUATION, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

# --- Data source ---------------------------------------------------------
SOURCE_REPO = "https://github.com/SakibShahriar95/Arabic-Poem-Emotion"
SOURCE_BRANCH = "main"
RAW_FILENAME = "Arabic Poems dataset.csv"
RAW_URL = ("https://raw.githubusercontent.com/SakibShahriar95/"
           "Arabic-Poem-Emotion/main/Arabic%20Poems%20dataset.csv")
README_URL = ("https://raw.githubusercontent.com/SakibShahriar95/"
              "Arabic-Poem-Emotion/main/README.md")
PAPER_DOI = "10.3390/computers12050089"
RAW_CSV = DATA_RAW / RAW_FILENAME

# --- Labels (encoding defined in the business-understanding report) -------
RAW_TO_EMOTION = {"joy": "Joy", "sad": "Sadness", "love": "Love"}
LABEL_MAP = {"Joy": 0, "Sadness": 1, "Love": 2}
EMOTIONS = list(LABEL_MAP)          # fixed order used everywhere

# Validated categorical palette (fixed slot order, never cycled)
EMOTION_COLORS = {"Sadness": "#2a78d6", "Joy": "#eb6834", "Love": "#1baf7a"}

RANDOM_STATE = 42
