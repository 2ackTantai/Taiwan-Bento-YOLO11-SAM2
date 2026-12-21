from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "datasets" / "bento"
CLEAN_DATASET_DIR = PROJECT_ROOT / "datasets" / "bento_clean"
SUPPLEMENT_DIR = PROJECT_ROOT / "datasets" / "bento_supplement"
REFERENCE_DIR = PROJECT_ROOT / "datasets" / "real_bento_test"
DATA_CONFIG = PROJECT_ROOT / "configs" / "data.yaml"
RUNS_DIR = PROJECT_ROOT / "runs"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
DEFAULT_IMAGE = PROJECT_ROOT / "img" / "img.png"

TRAIN_MODEL = WEIGHTS_DIR / "yolo11n.pt"
YOLO_MODEL = WEIGHTS_DIR / "bento_v9.pt"
SAM2_MODEL = WEIGHTS_DIR / "sam2.1_t.pt"
IMGSZ = 640
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.35
EXPECTED_NAMES = ["rice_staple", "meat", "vegetable", "egg"]
# V9 validation sweep. Keep inference size independent of training and export.
INFERENCE_IMGSZ = 640
CLASS_THRESHOLDS = {
    "rice_staple": CONF_THRESHOLD,
    "meat": CONF_THRESHOLD,
    "vegetable": 0.35,
    "egg": 0.15,
}

# Review rules are conservative starting points, separate from detection thresholds.
REVIEW_CONF_MARGIN = 0.05
MAX_BORDERLINE_DETECTIONS = 2
MIN_SAM_SCORE = 0.80
WARN_CROSS_OVERLAP = 0.15
MAX_CROSS_OVERLAP = 0.35
BRIGHTNESS_RANGE = (40, 220)
MIN_SHARPNESS = 40
