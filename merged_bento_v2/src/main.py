from pathlib import Path
import argparse
import cv2

from yolo_detect import detect_foods
from sam2_segment import SAM2Segmenter
from visualization import print_results, show_results


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

DEFAULT_IMAGE_PATH = str(PROJECT_DIR / "img" / "img.png")

SHOW_ROI_BINARY_WINDOWS = True
RESOLVE_OVERLAP = True


def get_image_path():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", default=None)
    args = parser.parse_args()

    path = (
        args.image
        or DEFAULT_IMAGE_PATH.strip()
        or input("請輸入圖片路徑：")
    )

    return Path(path.strip().strip('"').strip("'"))


def main():

    # 1. 讀取圖片
    img_path = get_image_path()

    if not img_path.is_file():
        raise FileNotFoundError(f"找不到圖片：{img_path}")

    image = cv2.imread(str(img_path))

    if image is None:
        raise ValueError(f"無法讀取圖片：{img_path}")

    # 2. YOLO 食物辨識
    detections = detect_foods(img_path)

    print(f"圖片：{img_path.name}")
    print(f"偵測到 {len(detections)} 個目標")

    if not detections:
        print("未偵測到食物")
        show_results(image, [], False)
        return

    # 3. SAM2 分割與面積計算
    segmenter = SAM2Segmenter()

    items = segmenter.segment_foods(
        image,
        detections,
        resolve_overlap=RESOLVE_OVERLAP
    )

    # 4. 輸出計算結果
    print_results(items, RESOLVE_OVERLAP)

    # 5. 顯示影像
    show_results(
        image,
        items,
        SHOW_ROI_BINARY_WINDOWS
    )


if __name__ == "__main__":
    main()