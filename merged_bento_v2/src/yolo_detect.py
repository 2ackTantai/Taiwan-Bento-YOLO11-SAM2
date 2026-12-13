from pathlib import Path
import cv2
import torch
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
WEIGHTS_PATH = PROJECT_DIR /"weights" / "best.pt"
DEFAULT_TEST_IMAGE = PROJECT_DIR / "img.png"

CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
IMGSZ = 640


def detect_foods(img_path: Path, weights_path: Path = WEIGHTS_PATH) -> list[dict]:
    """執行 YOLO11 辨識，回傳偵測到的目標清單。"""
    if not weights_path.exists():
        raise FileNotFoundError(f"找不到權重檔：{weights_path}")
    if not img_path.is_file():
        raise FileNotFoundError(f"找不到指定的圖片檔案：{img_path}")

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights_path))

    results = model.predict(
        source=str(img_path),
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        imgsz=IMGSZ,
        device=device,
        save=False,
        verbose=False,
    )

    result = results[0]
    boxes = result.boxes
    detections = []

    if boxes is None or len(boxes) == 0:
        return detections

    for box in boxes:
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        cls_name = model.names.get(cls_id, str(cls_id))
        bbox = [float(v) for v in box.xyxy[0].tolist()]

        detections.append({
            "label": cls_name,
            "conf": conf,
            "bbox": bbox,
        })

    return detections


def _standalone_run():
    """單獨執行 yolo_detect.py 時的測試流程。"""
    img_path = DEFAULT_TEST_IMAGE
    image = cv2.imread(str(img_path))
    if image is None:
        raise ValueError(f"無法讀取圖片內容：{img_path}")

    detections = detect_foods(img_path)
    print(f"[YOLO 單獨測試] 圖片：{img_path.name}，共找到 {len(detections)} 個目標")

    canvas = image.copy()
    for idx, det in enumerate(detections, start=1):
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        print(f"  {idx}. {det['label']} | 信心度：{det['conf']:.2f} | 座標：[{x1}, {y1}, {x2}, {y2}]")
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(
            canvas,
            f"{det['label']} {det['conf']:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )

    cv2.imshow("Standalone YOLO11 Detection", canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    _standalone_run()