"""集中設定圖片、模型和資料集的位置，以及辨識時使用的門檻。"""

from pathlib import Path

# 從這個檔案往上兩層找到專案根目錄，其他路徑都從這裡開始。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "datasets" / "bento"
CLEAN_DATASET_DIR = PROJECT_ROOT / "datasets" / "bento_clean"
SUPPLEMENT_DIR = PROJECT_ROOT / "datasets" / "bento_supplement"
REFERENCE_DIR = PROJECT_ROOT / "datasets" / "real_bento_test"
DATA_CONFIG = PROJECT_ROOT / "configs" / "data.yaml"
# 清理版資料集的檔案清單、人工修正表，以及已知會認錯的照片。
CLEAN_MANIFEST = PROJECT_ROOT / "configs" / "bento_clean_manifest.csv"
CLEAN_OVERRIDES = PROJECT_ROOT / "configs" / "clean_overrides.csv"
KNOWN_FAILURES = PROJECT_ROOT / "configs" / "known_failures.csv"
IMPORT_CLASSES = PROJECT_ROOT / "configs" / "import_classes.yaml"
REPORTS_DIR = PROJECT_ROOT / "reports"
RUNS_DIR = PROJECT_ROOT / "runs"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
DEFAULT_IMAGE = PROJECT_ROOT / "full_and_leftover" / "bento3_left.jpg"

# TRAIN_MODEL 是訓練起點，YOLO_MODEL 負責找食物，SAM2_MODEL 負責描出食物形狀。
TRAIN_MODEL = WEIGHTS_DIR / "yolo11n.pt"
YOLO_MODEL = WEIGHTS_DIR / "bento_v13.pt"
SAM2_MODEL = WEIGHTS_DIR / "sam2.1_t.pt"

# IMGSZ 用於訓練、評估和匯出。主程式辨識圖片時使用下方的 INFERENCE_IMGSZ。
IMGSZ = 640
# 信心度越高，模型越有把握。低於各類別門檻的框會被捨棄。
CONF_THRESHOLD = 0.25
# IoU 是兩個框的交集面積除以聯集面積。門檻越低，越容易刪掉重複框。
IOU_THRESHOLD = 0.35
# 順序對應標註編號 0 到 3。調換順序會讓編號對到錯的食物。
EXPECTED_NAMES = ["rice_staple", "meat", "vegetable", "egg"]

# 蛋的門檻依 V13 在驗證集的結果調整，其餘沿用 V9 選出的設定。調整這裡不會改變訓練尺寸。
INFERENCE_IMGSZ = 640
CLASS_THRESHOLDS = {
    "rice_staple": CONF_THRESHOLD,
    "meat": CONF_THRESHOLD,
    "vegetable": 0.35,
    "egg": 0.35,
}

# 以下設定用來檢查已找到的食物。分數高出偵測門檻不到 0.05 時，先標記為接近門檻。
REVIEW_CONF_MARGIN = 0.05
# 同一張圖中，接近信心度門檻的框超過這個數量就要人工確認。
MAX_BORDERLINE_DETECTIONS = 2
# SAM2 分數用來檢查食物輪廓，和 YOLO 的類別信心度分開判斷。
MIN_SAM_SCORE = 0.80
# 和其他類食物重疊達 15% 時警告。一份食物有超過 35% 被分給其他類時，暫停自動計算。
WARN_CROSS_OVERLAP = 0.15
MAX_CROSS_OVERLAP = 0.35
# 灰階亮度從 0（黑）到 255（白）。這裡檢查整個辨識區域的平均值。
BRIGHTNESS_RANGE = (40, 220)
# 邊緣越模糊，清晰度分數通常越低。這個門檻可依實際相機調整。
MIN_SHARPNESS = 40
