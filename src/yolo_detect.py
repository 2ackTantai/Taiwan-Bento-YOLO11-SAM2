"""偵測食物。其他程式可呼叫 detect_foods()，直接執行本檔則會顯示偵測框。"""

from functools import cache
from pathlib import Path
import cv2
import torch
from ultralytics import YOLO


if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    CONF_THRESHOLD, DEFAULT_IMAGE as DEFAULT_TEST_IMAGE, IMGSZ, IOU_THRESHOLD,
    YOLO_MODEL as WEIGHTS_PATH,
)

DEVICE = 0 if torch.cuda.is_available() else 'cpu'


@cache
def get_model() -> YOLO:
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(WEIGHTS_PATH)
    return YOLO(str(WEIGHTS_PATH))


def detect_foods(image) -> list[dict]:
    """每個食物回傳一筆資料，包含 label（名稱）、conf（信心度）和 bbox（框座標）。"""
    if image is None:
        raise ValueError("未提供有效圖片")
    if isinstance(image, (str, Path)) and not Path(image).is_file():
        raise FileNotFoundError(f"找不到指定的圖片檔案：{image}")

    results = get_model().predict(
        source=image,
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        imgsz=IMGSZ,
        device=DEVICE,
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
    for x1, y1, x2, y2, conf, cls in boxes.data.cpu().tolist():
        class_id = int(cls)
        label = results[0].names.get(class_id, str(class_id))
        if label == "soy_tofu":
            continue
        if label == "seafood":
            label = "meat"
        detections.append({
            "label": label,
            "conf": conf,
            "bbox": [x1, y1, x2, y2],
        })

    return detections


def _standalone_run():
    """用預設圖片測試，列印結果並在圖片上畫框。"""
    image = cv2.imread(str(DEFAULT_TEST_IMAGE))
    if image is None:
        raise ValueError(f"無法讀取圖片內容：{DEFAULT_TEST_IMAGE}")

    detections = detect_foods(image)
    print(f"[YOLO 單獨測試] 圖片：{DEFAULT_TEST_IMAGE.name}，共找到 {len(detections)} 個目標")

    green = (0, 220, 0)  # OpenCV 的顏色順序是藍、綠、紅（BGR）
    for idx, det in enumerate(detections, start=1):
        # 畫框時才將座標四捨五入，保留原始偵測資料的精度。
        x1, y1, x2, y2 = map(round, det["bbox"])
        label = det["label"]
        confidence = det["conf"]
        print(f"  {idx}. {label} | 信心度：{confidence:.2f} | 座標：[{x1}, {y1}, {x2}, {y2}]")

        cv2.rectangle(image, (x1, y1), (x2, y2), green, 2)
        # 文字放在框的上方，靠近圖片頂端時往下移，避免被裁掉。
        text_position = (x1, max(20, y1 - 8))
        cv2.putText(
            image, f"{label} {confidence:.2f}", text_position,
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, green, 2, cv2.LINE_AA,
        )

    cv2.imshow("Standalone YOLO11 Detection", image)
    cv2.waitKey(0)  # 等待按鍵後關閉視窗
    cv2.destroyAllWindows()


# 被 main.py 匯入時不會開啟測試視窗。
if __name__ == "__main__":
    _standalone_run()
