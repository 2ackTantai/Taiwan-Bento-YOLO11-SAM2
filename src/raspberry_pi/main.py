"""樹莓派辨識程式，使用 YOLO 和 SAM2。

模型服務（model_server.py）已啟動時交給服務處理，否則自行載入模型。
"""

import argparse
from contextlib import redirect_stdout
from functools import cache
from io import StringIO
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # 讓直接執行本檔也能找到專案的其他模組。
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "src.raspberry_pi"

from ..config import DEFAULT_IMAGE, EXPECTED_NAMES
from .model_server import request_image

# 使用模型服務時，用戶端不需要載入 PyTorch，所以相關模組在函式內才匯入。


@cache
def get_segmenter():
    """第一次使用時載入 SAM2，後續圖片共用。"""
    from .sam2_segment import SAM2Segmenter

    return SAM2Segmenter()


def analyze_image(image, *, roi=None, expected=EXPECTED_NAMES):
    """回傳每份食物的辨識結果和品質報告。沒有指定 roi 時自動找餐盒，流程與 src/main.py 相同。"""
    from ..quality import check_quality
    from ..tray_roi import find_tray, restore_coordinates, touches_edge
    from .yolo_detect import detect_foods

    manual = roi is not None
    if not manual:
        roi = find_tray(image)
    frame = image
    if roi:
        x, y, right, bottom = roi
        frame = image[y:bottom, x:right].copy()
    items = detect_foods(frame)
    if items:
        items = get_segmenter().segment_foods(frame, items)
        if roi:
            # 把裁切圖上的位置搬回原圖。
            items = restore_coordinates(items, image, roi)
    tray_status = "manual" if manual else "auto" if roi else "missing"
    if tray_status == "auto" and touches_edge(items, roi):
        tray_status = "cut_off"
    report = check_quality(frame, items, tray_status, expected)
    report["roi"] = roi
    return items, report


def build_windows(image, items, roi, montage):
    """回傳視窗標題和縮小後的結果圖。"""
    import cv2
    from .sam2_segment import draw_detections_with_area, resize_for_display
    from ..visualization import build_roi_binary_montage

    if roi:
        x, y, right, bottom = roi
        image = image.copy()
        cv2.rectangle(image, (x, y), (right - 1, bottom - 1), (255, 220, 0), 2)
    windows = {"YOLO11 + SAM2 Segmentation":
               resize_for_display(draw_detections_with_area(image, items))}
    grid = build_roi_binary_montage(items) if montage else None
    if grid is not None:
        windows["Cropped ROI | SAM2 Binary Mask"] = resize_for_display(grid)
    return windows


def analyze(path, gui, montage):
    """辨識一張圖片，回傳報告文字和要顯示的視窗圖片。"""
    import cv2
    from ..quality import print_quality
    from ..visualization import print_results

    if not path.is_file():
        raise FileNotFoundError(f"找不到圖片：{path}")
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"無法讀取圖片：{path}")

    items, report = analyze_image(image)
    roi = report["roi"]
    with redirect_stdout(StringIO()) as output:
        if roi:
            print(f"餐盒 ROI（左上、右下）：{roi}")
        print(f"圖片：{path.name}，偵測到 {len(items)} 個目標")
        if items:
            if report["auto_areas"] is None:
                print("以下面積僅供人工檢查。")
            print_results(items)
        else:
            print("未偵測到食物")
        print_quality(report)
    return output.getvalue(), build_windows(image, items, roi, montage) if gui else {}


def show_windows(windows):
    """開啟所有結果視窗，按任意鍵後關閉。"""
    import cv2

    for title, frame in windows.items():
        cv2.imshow(title, frame)
    print("\n按任意鍵關閉視窗...", flush=True)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # 讓 OpenCV 處理關閉視窗的事件


def main():
    """依序處理指定的圖片，印出報告並視需要開啟視窗。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="*", type=Path, default=[DEFAULT_IMAGE])
    parser.add_argument("--no-gui", action="store_true", help="只印出結果，略過繪圖和視窗")
    parser.add_argument("--no-montage", action="store_true", help="不顯示逐項對照圖")
    args = parser.parse_args()

    for path in args.images:
        gui, montage = not args.no_gui, not args.no_montage
        result = request_image(path, gui, montage)
        if result is None:
            print("模型服務未啟動，改為自行載入模型。", flush=True)
            result = analyze(path, gui, montage)
        report, windows = result
        print(report, end="", flush=True)
        if windows:
            show_windows(windows)


if __name__ == "__main__":
    main()
