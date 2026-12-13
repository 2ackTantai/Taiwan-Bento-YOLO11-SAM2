from pathlib import Path
import cv2
import torch
from ultralytics import YOLO


# ================= 設定區 =================

BASE_DIR = Path(__file__).resolve().parent.parent

WEIGHTS_PATH = (
    BASE_DIR
    / "runs"
    / "bento_foodseg"
    / "yolo11n_quick_test_416"
    / "weights"
    / "v3_best.pt"
)

DEFAULT_IMAGE_PATH = str(BASE_DIR / "img" / "img.png")

CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
IMGSZ = 416

# ==========================================



def get_image_path() -> Path:
    """取得要偵測的圖片路徑（支援直接拖曳檔案進終端機或貼上含引號的路徑）。"""
    if DEFAULT_IMAGE_PATH.strip():
        raw_path = DEFAULT_IMAGE_PATH.strip().strip('"').strip("'")
        return Path(raw_path)

    user_input = input("請輸入圖片路徑（可直接將圖片拖曳至此後按 Enter）：").strip()
    cleaned_path = user_input.strip('"').strip("'")
    return Path(cleaned_path)


def main():
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"找不到權重檔：{WEIGHTS_PATH}")

    img_path = get_image_path()
    if not img_path.is_file():
        raise FileNotFoundError(f"找不到指定的圖片檔案：{img_path}")

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(WEIGHTS_PATH))

    results = model.predict(
        source=str(img_path),
        conf=CONF_THRESHOLD,
        iou=IOU_THRESHOLD,
        imgsz=IMGSZ,
        device=device,
        save=False,     # 不儲存結果檔案到硬碟
        verbose=False,
    )

    result = results[0]
    boxes = result.boxes

    print(f"\n圖片：{img_path.name}")
    if boxes is None or len(boxes) == 0:
        print("偵測結果：未偵測到任何目標。")
    else:
        print(f"偵測結果：共找到 {len(boxes)} 個目標")
        for idx, box in enumerate(boxes, start=1):
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            cls_name = model.names.get(cls_id, str(cls_id))
            x1, y1, x2, y2 = [round(v, 1) for v in box.xyxy[0].tolist()]
            print(f"  {idx}. {cls_name} | 信心度：{conf:.2f} | 座標：[{x1}, {y1}, {x2}, {y2}]")

    annotated_img = result.plot()
    max_w, max_h = 1280, 800
    h, w = annotated_img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    display_img = (
        cv2.resize(annotated_img, (int(w * scale), int(h * scale)))
        if scale < 1.0
        else annotated_img
    )

    cv2.imshow("YOLO11 Food Detection", display_img)
    print("按鍵盤任意鍵可關閉視窗...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()