"""回傳 YOLO 食物偵測結果。"""

from functools import cache
from pathlib import Path

import torch
from ultralytics import YOLO

from .config import (CLASS_THRESHOLDS, CONF_THRESHOLD, INFERENCE_IMGSZ,
                     IOU_THRESHOLD, YOLO_MODEL as WEIGHTS_PATH)


@cache
def get_model() -> YOLO:
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(WEIGHTS_PATH)
    return YOLO(str(WEIGHTS_PATH))


def detect_foods(image, *, conf=None, iou=IOU_THRESHOLD, imgsz=INFERENCE_IMGSZ) -> list[dict]:
    """每個食物回傳一筆資料，包含 label（名稱）、conf（信心度）和 bbox（框座標）。"""
    if image is None:
        raise ValueError("未提供有效圖片")
    if isinstance(image, (str, Path)) and not Path(image).is_file():
        raise FileNotFoundError(f"找不到指定的圖片檔案：{image}")

    results = get_model().predict(
        source=image,
        conf=min(CLASS_THRESHOLDS.values()) if conf is None else conf,
        iou=iou,
        imgsz=imgsz,
        device=0 if torch.cuda.is_available() else "cpu",
        save=False,
        verbose=False,
    )

    # YOLO 每張圖回傳一份結果。這裡只傳入一張，所以取第 0 筆。
    boxes = results[0].boxes
    if boxes is None:
        return []

    # 每個框代表一個偵測目標。沒有框時，迴圈會跳過並回傳空清單。
    detections = []
    # 整批取回座標、信心度與類別，避免逐框同步 GPU。
    for x1, y1, x2, y2, score, cls in boxes.data.cpu().tolist():
        class_id = int(cls)
        label = results[0].names.get(class_id, str(class_id))
        if label == "soy_tofu":
            continue
        if label == "seafood":
            label = "meat"
        threshold = CLASS_THRESHOLDS.get(label, CONF_THRESHOLD) if conf is None else conf
        if score < threshold:
            continue
        detections.append({
            "label": label,
            "conf": score,
            "bbox": [x1, y1, x2, y2],
        })

    return detections
