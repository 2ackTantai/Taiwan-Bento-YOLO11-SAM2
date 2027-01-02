"""樹莓派版食物偵測，使用原始的 .pt 模型。模型和門檻沿用 src/config.py。"""

from functools import cache

from ultralytics import YOLO

from ..config import CLASS_THRESHOLDS, INFERENCE_IMGSZ as IMGSZ, IOU_THRESHOLD, YOLO_MODEL


@cache
def get_model():
    """第一次使用時載入模型，後續圖片共用。"""
    if not YOLO_MODEL.is_file():
        raise FileNotFoundError(f"找不到 YOLO 模型：{YOLO_MODEL}")
    return YOLO(str(YOLO_MODEL))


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
