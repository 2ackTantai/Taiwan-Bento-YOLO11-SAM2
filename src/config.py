from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "datasets" / "bento"
CLEAN_DATASET_DIR = PROJECT_ROOT / "datasets" / "bento_clean"
REFERENCE_DIR = PROJECT_ROOT / "datasets" / "real_bento_test"
DATA_CONFIG = PROJECT_ROOT / "configs" / "data.yaml"
RUNS_DIR = PROJECT_ROOT / "runs"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
DEFAULT_IMAGE = PROJECT_ROOT / "img" / "test2.jpg"

TRAIN_MODEL = WEIGHTS_DIR / "yolo11n.pt"
YOLO_MODEL = WEIGHTS_DIR / "bento_v9.pt"
SAM2_MODEL = WEIGHTS_DIR / "sam2.1_t.pt"
IMGSZ = 640
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
EXPECTED_NAMES = ["rice_staple", "meat", "vegetable", "egg"]
