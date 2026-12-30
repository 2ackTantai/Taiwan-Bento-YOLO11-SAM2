"""樹莓派版食物偵測，使用 NCNN 模型。門檻沿用 src/config.py。"""

from functools import cache

from ultralytics import YOLO

from ..config import CLASS_THRESHOLDS, IOU_THRESHOLD, WEIGHTS_DIR

NCNN_MODEL = WEIGHTS_DIR / "v14_640_ncnn_model"
IMGSZ = 640  # 匯出時已固定，改尺寸需要重新匯出模型


@cache
def get_model():
    """第一次使用時載入模型，後續圖片共用。"""
    if not NCNN_MODEL.is_dir():
        raise FileNotFoundError(f"找不到 NCNN 模型資料夾：{NCNN_MODEL}")
    # 直接指定 task，避免 Ultralytics 自行猜測並顯示警告。
    return YOLO(str(NCNN_MODEL), task="detect")


def detect_foods(image):
    """每個食物回傳一筆資料，包含 label（名稱）、conf（信心度）和 bbox（框座標）。"""
    # 先用最低的門檻找候選框，再依各類別的門檻篩選。
    result = get_model().predict(
        source=image,
        conf=min(CLASS_THRESHOLDS.values()),
        iou=IOU_THRESHOLD,
        imgsz=IMGSZ,
        device="cpu",
        save=False,
        verbose=False,
    )[0]
    detections = []
    for x1, y1, x2, y2, score, cls in result.boxes.data.cpu().tolist():
        label = result.names[int(cls)]
        if score >= CLASS_THRESHOLDS[label]:
            detections.append({"label": label, "conf": score, "bbox": [x1, y1, x2, y2]})
    return detections
