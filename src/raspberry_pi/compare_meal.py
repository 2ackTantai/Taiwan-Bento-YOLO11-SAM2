"""樹莓派版餐前餐後比較，使用 YOLO 和縮小輸入的 SAM2。

模型服務（model_server.py）已啟動時交給服務處理，否則自行載入模型。
面積換算、比較規則和對照圖沿用 src/compare_meal.py。
"""

import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # 讓直接執行本檔也能找到專案的其他模組。
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "src.raspberry_pi"

from ..config import EXPECTED_NAMES
from .main import analyze_image, show_windows
from .model_server import request_compare

# 使用模型服務時，用戶端不需要載入 PyTorch，所以相關模組在函式內才匯入。


def measure(path, expected, before=None, roi=None):
    """回傳各類食物的總面積、餐盒範圍面積、品質報告和（照片, 食物, 餐盒範圍）。

    流程與 src/compare_meal.py 的 measure 相同，只換成樹莓派版的辨識。
    before 是餐前照片的（照片, 食物, 餐盒範圍）。餐盒沒動時會沿用它的範圍。
    指定 roi 時直接使用該範圍，不自動找餐盒。
    """
    import cv2
    from ..compare_meal import reuse_roi
    from ..sam2_segment import summarize_areas
    from ..tray_roi import find_tray, touches_edge

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"無法讀取圖片：{path}")
    manual = roi is not None
    tray = tuple(roi) if manual else find_tray(image)
    # 找不到餐盒外框時，改用整張照片換算並要求人工確認。
    roi = tray or (0, 0, image.shape[1], image.shape[0])
    reused = before and not manual and reuse_roi(roi, image.shape, before[2], before[0].shape)
    roi = reused or roi
    items, report = analyze_image(image, roi=roi, expected=expected)
    report["reused_roi"] = bool(reused)
    report["manual_roi"] = manual
    if touches_edge(items, roi):
        report.update(status="REVIEW", tray="cut_off", auto_areas=None)
    if tray is None:
        report.update(status="REVIEW", tray="missing", auto_areas=None)
    x, y, right, bottom = roi
    return summarize_areas(items), (right - x) * (bottom - y), report, (image, items, roi)


def print_comparison(before_name, after_name, before_report, after_report, rows):
    """印出兩張照片的狀態和各類食物的面積變化。"""
    from ..compare_meal import remaining_text

    print(f"餐前：{before_name}（{before_report['status']}）")
    print(f"餐後：{after_name}（{after_report['status']}）")
    if "missing" in (before_report["tray"], after_report["tray"]):
        print("注意：找不到餐盒邊緣，改用整張照片換算。兩張的拍攝距離和角度必須相同，面積才準。")
    elif after_report["manual_roi"]:
        print("兩張照片都使用畫面上對準框的範圍。")
    elif after_report["reused_roi"]:
        print("餐盒沒有移動，餐後沿用餐前的 ROI。")
    else:
        print("注意：餐盒位置或拍攝距離可能改變，餐後已重新定位 ROI，面積誤差會比較大。")
    print("\n同類食物已加總，餐後面積已換算成餐前照片的大小（px²）。")
    print("飯的面積包含蓋在上面的肉。")
    print("食物類別         餐前面積     餐後面積     吃掉的面積     剩餘")
    for label, (full, left, eaten, note) in rows.items():
        result = note if eaten is None else f"{eaten:>10,}{remaining_text(full, eaten):>9}"
        print(f"{label:<15}{full:>10,}{left:>13,}     {result}")
    if "REVIEW" in (before_report["status"], after_report["status"]):
        print("\n有照片需要人工確認，以上面積僅供參考。請用 src/raspberry_pi/main.py 查看原因。")


def compare(before_path, after_path, expected, gui, roi=None):
    """比較兩張照片，回傳報告文字和要顯示的視窗圖片。指定 roi 時兩張都使用該範圍。"""
    from ..compare_meal import build_view, compare_areas

    before, before_tray, before_report, before_photo = measure(before_path, expected, roi=roi)
    after, after_tray, after_report, after_photo = measure(
        after_path, expected, before_photo, roi)
    scale = before_tray / after_tray
    rows = compare_areas(before, after, scale)
    with redirect_stdout(StringIO()) as output:
        print_comparison(before_path.name, after_path.name, before_report, after_report, rows)
    windows = {"Before | After": build_view(before_photo, after_photo, scale, rows)} if gui else {}
    return output.getvalue(), windows


def main():
    """讀入餐前和餐後照片，印出面積變化並視需要開啟視窗。"""
    parser = argparse.ArgumentParser(description="比較餐前和餐後照片的食物面積。")
    parser.add_argument("before", type=Path, help="餐前照片")
    parser.add_argument("after", type=Path, help="餐後照片")
    parser.add_argument("--expected", nargs="+", choices=EXPECTED_NAMES, default=EXPECTED_NAMES,
                        help="這個便當應該有的食物類別")
    parser.add_argument("--no-gui", action="store_true", help="只印出結果，不顯示照片")
    args = parser.parse_args()
    for path in (args.before, args.after):
        if not path.is_file():
            parser.error(f"找不到圖片：{path}")

    gui = not args.no_gui
    result = request_compare(args.before, args.after, args.expected, gui)
    if result is None:
        print("模型服務未啟動，改為自行載入模型。", flush=True)
        result = compare(args.before, args.after, args.expected, gui)
    report, windows = result
    print(report, end="", flush=True)
    if windows:
        show_windows(windows)


if __name__ == "__main__":
    main()
