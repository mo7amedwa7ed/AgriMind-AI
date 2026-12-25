from pathlib import Path

HERE = Path(__file__).resolve()
CANDIDATES = [HERE.parents[2], HERE.parents[1], Path.cwd()]

PROJECT_ROOT = next(
    (p for p in CANDIDATES if (p / "models").is_dir()),
    HERE.parents[2],
)

MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "Data"

CROP_DATA = DATA_DIR / "Crop Recommendation Dataset" / "Crop_recommendation.csv"
YIELD_DATA = DATA_DIR / "crop Yeild prediction dataset" / "crop_yield_train.csv"
IRRIGATION_DATA = DATA_DIR / "Irrigation Prediction Dataset" / "train.csv"
