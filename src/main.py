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
from .tray_roi import find_tray, restore_coordinates
from .visualization import print_results, show_results
from .yolo_detect import detect_foods


RESOLVE_OVERLAP = True          # 同一個像素只分給一個食物，避免重複計算面積
SHOW_ROI_BINARY_WINDOWS = True  # 額外顯示每個食物的彩色裁切圖與黑白遮罩


@cache
def get_segmenter():
    """第一次偵測到食物時才載入 SAM2，後續圖片共用。"""
    return SAM2Segmenter()


def process_image(image, *, roi="auto"):
    """roi 可為 auto、None（整張）或原圖的 (x1, y1, x2, y2)。"""
    if roi == "auto":
        roi = find_tray(image)
    frame = image
    if roi is not None:
        x, y, right, bottom = roi
        h, w = image.shape[:2]
        if not (0 <= x < right <= w and 0 <= y < bottom <= h):
            raise ValueError(f"餐盒 ROI {roi} 超出圖片或範圍無效，原圖尺寸 {w} × {h}")
        frame = image[y:bottom, x:right].copy()
    detections = detect_foods(frame)
    if not detections:
        return []
    items = get_segmenter().segment_foods(frame, detections, resolve_overlap=RESOLVE_OVERLAP)
    return restore_coordinates(items, image, roi) if roi is not None else items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="*", type=Path, default=[DEFAULT_IMAGE])
    parser.add_argument("--no-gui", action="store_true", help="只印出結果，略過繪圖和視窗")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-roi", action="store_true", help="略過餐盒定位，使用整張圖片")
    mode.add_argument("--roi", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"),
                      help="指定餐盒左上與右下角的原圖像素座標")
    args = parser.parse_args()

    for path in args.images:
        if not path.is_file():
            raise FileNotFoundError(f"找不到圖片：{path}")
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"無法讀取圖片：{path}")

        roi = None
        if args.roi:
            roi = tuple(args.roi)
        elif not args.no_roi:
            roi = find_tray(image)
        if roi:
            print(f"餐盒 ROI（左上、右下）：{roi}")
        elif not args.no_roi:
            print("找不到可靠的餐盒外框，使用整張圖片")
        try:
            items = process_image(image, roi=roi)
        except ValueError as exc:
            parser.error(f"{path.name}：{exc}")
        print(f"圖片：{path.name}，偵測到 {len(items)} 個目標")
        if items:
            print_results(items, resolve_overlap=RESOLVE_OVERLAP)
        else:
            print("未偵測到食物")
        if not args.no_gui:
            if roi:
                x, y, right, bottom = roi
                image = image.copy()
                cv2.rectangle(image, (x, y), (right - 1, bottom - 1), (255, 220, 0), 2)
            show_results(image, items, show_montage=SHOW_ROI_BINARY_WINDOWS)


# 直接執行本檔才啟動辨識，其他程式匯入時不會自動開啟視窗。
if __name__ == "__main__":
    main()
