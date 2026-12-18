from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "datasets" / "bento"
DATA_CONFIG = PROJECT_ROOT / "configs" / "data.yaml"
RUNS_DIR = PROJECT_ROOT / "runs"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
DEFAULT_IMAGE = PROJECT_ROOT / "img" / "img.png"

TRAIN_MODEL = WEIGHTS_DIR / "best.pt"
YOLO_MODEL = WEIGHTS_DIR / "bento_v7.pt"
SAM2_MODEL = WEIGHTS_DIR / "sam2.1_t.pt"
IMGSZ = 640
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
EXPECTED_NAMES = ["rice_staple", "meat", "vegetable", "egg"]
