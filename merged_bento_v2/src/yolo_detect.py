"""偵測食物。其他程式可呼叫 detect_foods()，直接執行本檔則會顯示偵測框。"""

from pathlib import Path
import cv2
import torch
from ultralytics import YOLO


# 從 src 往上一層找到專案目錄，讓路徑不受執行位置影響。
PROJECT_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = (
    PROJECT_DIR / "weights" / "v4.pt"
)
DEFAULT_TEST_IMAGE = PROJECT_DIR / "img" / "img.png"

CONF_THRESHOLD = 0.25  # 信心度門檻，調高會篩掉更多低分的框
IOU_THRESHOLD = 0.45   # 同類框的重疊比例超過此值時，優先保留高分框
IMGSZ = 640            # 模型推論時的目標影像尺寸（像素）


def detect_foods(img_path: Path, weights_path: Path = WEIGHTS_PATH) -> list[dict]:
    """每個食物回傳一筆資料，包含 label（名稱）、conf（信心度）和 bbox（框座標）。"""
    # 1. 先檢查檔案，避免載入模型後才發現路徑有誤。
    if not weights_path.exists():
        raise FileNotFoundError(f"找不到權重檔：{weights_path}")
    if not img_path.is_file():
        raise FileNotFoundError(f"找不到指定的圖片檔案：{img_path}")

    # 2. 載入訓練好的模型。有 CUDA 時使用第一張顯示卡，否則使用 CPU。
    model = YOLO(str(weights_path))
    results = model.predict(
        source=str(img_path),
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        imgsz=IMGSZ,
        device=0 if torch.cuda.is_available() else "cpu",
        save=False,
        verbose=False,
    )

    # 3. YOLO 每張圖回傳一份結果。這裡只傳入一張，所以取第 0 筆。
    boxes = results[0].boxes
    if boxes is None:
        return []

    # 4. 每個框代表一個偵測目標。沒有框時，迴圈會跳過並回傳空清單。
    detections = []
    for box in boxes:
        class_id = int(box.cls[0].item())
        # 舊版六類模型仍會輸出豆製品和海鮮，先轉成目前的四類再交給 SAM2。
        label = model.names.get(class_id, str(class_id))
        if label == "soy_tofu":
            continue
        if label == "seafood":
            label = "meat"
        detections.append({
            "label": label,
            "conf": box.conf[0].item(),  # 將單一數值從張量取出
            "bbox": box.xyxy[0].tolist(),  # 原圖像素座標 [左上 x, 左上 y, 右下 x, 右下 y]
        })

    return detections


def _standalone_run():
    """用預設圖片測試，列印結果並在圖片上畫框。"""
    image = cv2.imread(str(DEFAULT_TEST_IMAGE))
    if image is None:
        raise ValueError(f"無法讀取圖片內容：{DEFAULT_TEST_IMAGE}")

    detections = detect_foods(DEFAULT_TEST_IMAGE)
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
