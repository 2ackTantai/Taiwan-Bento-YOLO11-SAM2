"""回傳 YOLO 食物偵測結果。"""

from functools import cache
from pathlib import Path

import torch
from ultralytics import YOLO

from .config import (CLASS_THRESHOLDS, CONF_THRESHOLD, INFERENCE_IMGSZ,
                     IOU_THRESHOLD, YOLO_MODEL as WEIGHTS_PATH)


@cache
def get_model() -> YOLO:
    """第一次使用時載入 YOLO，之後用同一個模型處理其他圖片。"""
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(WEIGHTS_PATH)
    return YOLO(str(WEIGHTS_PATH))


def set_model(path):
    """改用另一個 YOLO 權重，之後的偵測都會使用它。"""
    global WEIGHTS_PATH
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到模型：{path}")
    WEIGHTS_PATH = path
    get_model.cache_clear()


def detect_foods(image, *, conf=None, iou=IOU_THRESHOLD, imgsz=INFERENCE_IMGSZ) -> list[dict]:
    """每個食物回傳一筆資料，包含 label（名稱）、conf（信心度）和 bbox（框座標）。"""
    if image is None:
        raise ValueError("未提供有效圖片")
    if isinstance(image, (str, Path)) and not Path(image).is_file():
        raise FileNotFoundError(f"找不到指定的圖片檔案：{image}")

    # 先用所有類別中最低的門檻找候選框，避免提前漏掉分數較低的蛋。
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
        # 相容舊模型的類別名稱。這個專案略過豆製品，海鮮算在肉類裡。
        if label == "soy_tofu":
            continue
        if label == "seafood":
            label = "meat"
        # 平常依食物類別篩選。手動指定 conf 時，所有類別都改用同一個值。
        threshold = CLASS_THRESHOLDS.get(label, CONF_THRESHOLD) if conf is None else conf
        if score < threshold:
            continue
        # 框的四個數字依序是左、上、右、下，單位是輸入圖片的像素。
        detections.append({
            "label": label,
            "conf": score,
            "bbox": [x1, y1, x2, y2],
        })

    return detections
