"""便當辨識主程式。依序讀圖、偵測食物、分割並顯示面積。"""

import argparse
from functools import cache
from pathlib import Path

import cv2

if __name__ == "__main__" and not __package__:
    # Keep python src/main.py working alongside python -m src.main.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .config import DEFAULT_IMAGE
from .sam2_segment import SAM2Segmenter
from .visualization import print_results, show_results
from .yolo_detect import detect_foods


RESOLVE_OVERLAP = True          # 同一個像素只分給一個食物，避免重複計算面積
SHOW_ROI_BINARY_WINDOWS = True  # 額外顯示每個食物的彩色裁切圖與黑白遮罩


@cache
def get_segmenter():
    """第一次偵測到食物時才載入 SAM2，後續圖片共用。"""
    return SAM2Segmenter()


def process_image(image):
    """連續處理不同照片時，傳入 OpenCV 讀取的 BGR 影像。"""
    detections = detect_foods(image)
    if not detections:
        return []
    return get_segmenter().segment_foods(image, detections, resolve_overlap=RESOLVE_OVERLAP)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="*", type=Path, default=[DEFAULT_IMAGE])
    parser.add_argument("--no-gui", action="store_true", help="只印出結果，略過繪圖和視窗")
    args = parser.parse_args()

    for path in args.images:
        if not path.is_file():
            raise FileNotFoundError(f"找不到圖片：{path}")
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"無法讀取圖片：{path}")

        items = process_image(image)
        print(f"圖片：{path.name}，偵測到 {len(items)} 個目標")
        if items:
            print_results(items, resolve_overlap=RESOLVE_OVERLAP)
        else:
            print("未偵測到食物")
        if not args.no_gui:
            show_results(image, items, show_montage=SHOW_ROI_BINARY_WINDOWS)


# 直接執行本檔才啟動辨識，其他程式匯入時不會自動開啟視窗。
if __name__ == "__main__":
    main()
