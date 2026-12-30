"""比較餐前和餐後照片，同類食物加總後比較面積。餐後面積會換算成餐前照片的大小。"""

import argparse
from pathlib import Path

import cv2
import numpy as np

if __name__ == "__main__" and not __package__:
    # 讓直接執行本檔也能找到專案的其他模組。
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"

from .config import EXPECTED_NAMES
from .main import analyze_image
from .sam2_segment import (COLORS, draw_detections_with_area, resize_for_display,
                           summarize_areas)
from .tray_roi import find_tray, touches_edge
from .visualization import fit_canvas

TOLERANCE = 0.05  # 餐後最多比餐前多 5% 時視為量測誤差，當作完全沒吃
SAME_TRAY_IOU = 0.95  # 兩個餐盒範圍重疊達 95% 時，視為餐盒沒動


def reuse_roi(roi, shape, before_roi, before_shape):
    """餐盒沒動時，回傳換算到餐後照片的餐前 ROI。餐盒移動或照片比例不同時回傳 None。"""
    sy, sx = shape[0] / before_shape[0], shape[1] / before_shape[1]
    if abs(sx / sy - 1) > 0.01:
        return None
    scaled = tuple(round(v * s) for v, s in zip(before_roi, (sx, sy, sx, sy)))
    width = max(0, min(roi[2], scaled[2]) - max(roi[0], scaled[0]))
    height = max(0, min(roi[3], scaled[3]) - max(roi[1], scaled[1]))
    shared = width * height
    total = sum((r - x) * (b - y) for x, y, r, b in (roi, scaled)) - shared
    return scaled if shared / total >= SAME_TRAY_IOU else None


def measure(path, expected=EXPECTED_NAMES, before=None):
    """回傳各類食物的總面積、餐盒範圍面積、品質報告和畫圖用的（照片, 食物, 餐盒範圍）。找不到餐盒時用整張照片代替。

    before 是餐前照片的（照片, 食物, 餐盒範圍）。餐盒沒動時會沿用它的範圍。
    """
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"無法讀取圖片：{path}")
    tray = find_tray(image)
    # 餐盒填滿畫面時看不到桌面，找不到外框，改用整張照片換算並要求人工確認。
    roi = tray or (0, 0, image.shape[1], image.shape[0])
    reused = before and reuse_roi(roi, image.shape, before[2], before[0].shape)
    roi = reused or roi
    items, report = analyze_image(image, roi=roi, expected=expected)
    report["reused_roi"] = bool(reused)
    if touches_edge(items, roi):
        # 指定 ROI 時 analyze_image 不檢查邊緣，這裡補上，避免採用沒拍完整的食物。
        report.update(status="REVIEW", tray="cut_off", auto_areas=None)
    if tray is None:
        report.update(status="REVIEW", tray="missing", auto_areas=None)
    # shortcut: 用餐盒的外接方框換算大小，餐前餐後角度不同就會有誤差，需要時改用透視校正。
    x, y, right, bottom = roi
    return summarize_areas(items), (right - x) * (bottom - y), report, (image, items, roi)


def compare_areas(before, after, scale):
    """逐類回傳（餐前面積, 換算後的餐後面積, 吃掉的面積, 說明）。資料不可靠時，吃掉的面積是 None。"""
    after = {label: area * scale for label, area in after.items()}
    rows = {}
    for label in EXPECTED_NAMES:
        full, left = before.get(label, 0), round(after.get(label, 0))
        if not full and not left:
            continue
        if label == "rice_staple" and full and left:
            # 肉鋪在飯上，所以飯的範圍包含肉。餐後剩下的肉底下也可能有飯，兩邊都要加。
            # shortcut: 假設肉都在飯上，肉有自己的格子時會算錯，遇到這種便當再分開處理。
            full += before.get("meat", 0)
            left = round(after[label] + after.get("meat", 0))
        eaten, note = None, ""
        if not full:
            note = "餐前沒偵測到，無法比較"
        elif not left:
            note = "餐後沒偵測到，請確認是吃完還是漏判"
        elif left > full * (1 + TOLERANCE):
            note = "餐後比餐前多，可能是餐前被遮住或分割錯誤"
        else:
            eaten = max(0, full - left)
        rows[label] = full, left, eaten, note
    return rows


def remaining_text(full, eaten):
    """剩餘比例是餐後占餐前的百分比，無法比較時顯示 N/A。"""
    return "N/A" if eaten is None else f"{1 - eaten / full:.0%}"


def draw_table(rows, width):
    """畫出面積表，放在對照圖下方。OpenCV 不支援中文，所以欄位用英文。"""
    lines = [("Class", "Before (px)", "After (px)", "Eaten (px)", "Left (%)")]
    for label, (full, left, eaten, _) in rows.items():
        name = "rice" if label == "rice_staple" else label
        lines.append((name, f"{full:,}", f"{left:,}", "N/A" if eaten is None else f"{eaten:,}",
                      remaining_text(full, eaten)))
    table = np.full((40 * len(lines) + 16, width, 3), 30, np.uint8)
    for i, line in enumerate(lines):
        color = COLORS.get(list(rows)[i - 1]) if i else (255, 255, 255)
        for text, x in zip(line, (0.03, 0.25, 0.45, 0.65, 0.85)):
            cv2.putText(table, text, (round(x * width), 40 * i + 34), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, color, 2, cv2.LINE_AA)
    return table


def build_view(before, after, scale, rows):
    """左邊餐前、右邊餐後，都畫上餐盒範圍（青色框）和分割結果。餐後標示換算後的面積，下方是面積表。"""
    panels = []
    for (image, items, (x, y, right, bottom)), factor in ((before, 1), (after, scale)):
        items = [dict(item, area_px=round(item["area_px"] * factor)) for item in items]
        drawn = draw_detections_with_area(image, items)
        # 框線跟著照片大小變粗，兩張縮放後看起來才一樣。
        cv2.rectangle(drawn, (x, y), (right - 1, bottom - 1), (255, 220, 0),
                      max(2, round(max(image.shape) / 250)))
        panels.append(fit_canvas(drawn, 900, 900, cv2.INTER_AREA))
    # 切掉上下共同的黑邊，讓橫式照片在視窗裡大一點。
    view = np.hstack(panels)
    used = np.flatnonzero(view.any(axis=(1, 2)))
    table = draw_table(rows, 1600)
    # 照片先縮小並留出表格的高度，最後才加上表格，文字才不會模糊。
    photos = resize_for_display(view[used[0]:used[-1] + 1], max_w=1600, max_h=800 - len(table))
    pad = table.shape[1] - photos.shape[1]
    photos = cv2.copyMakeBorder(photos, 0, 0, pad // 2, pad - pad // 2, cv2.BORDER_CONSTANT)
    return np.vstack([photos, table])


def main():
    """讀入餐前和餐後照片，印出各類食物的面積變化並顯示照片。加上 --no-gui 就不開視窗。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="餐前照片")
    parser.add_argument("after", type=Path, help="餐後照片")
    parser.add_argument("--expected", nargs="+", choices=EXPECTED_NAMES, default=EXPECTED_NAMES,
                        help="這個便當應該有的食物類別")
    parser.add_argument("--no-gui", action="store_true", help="只印出結果，不顯示照片")
    args = parser.parse_args()
    try:
        before, before_tray, before_report, before_photo = measure(args.before, args.expected)
        after, after_tray, after_report, after_photo = measure(
            args.after, args.expected, before_photo)
    except ValueError as exc:
        parser.error(str(exc))

    print(f"餐前：{args.before.name}（{before_report['status']}）")
    print(f"餐後：{args.after.name}（{after_report['status']}）")
    if "missing" in (before_report["tray"], after_report["tray"]):
        print("注意：找不到餐盒邊緣，改用整張照片換算。兩張的拍攝距離和角度必須相同，面積才準。")
    elif after_report["reused_roi"]:
        print("餐盒沒有移動，餐後沿用餐前的 ROI。")
    else:
        print("注意：餐盒位置或拍攝距離可能改變，餐後已重新定位 ROI，面積誤差會比較大。")
    print("\n同類食物已加總，餐後面積已換算成餐前照片的大小（px²）。")
    print("飯的面積包含蓋在上面的肉。")
    print("食物類別         餐前面積     餐後面積     吃掉的面積     剩餘")
    scale = before_tray / after_tray
    rows = compare_areas(before, after, scale)
    for label, (full, left, eaten, note) in rows.items():
        print(f"{label:<15}{full:>10,}{left:>13,}     {note if eaten is None else f'{eaten:>10,}{remaining_text(full, eaten):>9}'}")
    if "REVIEW" in (before_report["status"], after_report["status"]):
        print("\n有照片需要人工確認，以上面積僅供參考。請用 src/main.py 查看原因。")
    if not args.no_gui:
        cv2.imshow("Before | After", build_view(before_photo, after_photo, scale, rows))
        print("\n按任意鍵關閉視窗...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        cv2.waitKey(1)  # 讓 OpenCV 處理關閉視窗的事件


if __name__ == "__main__":
    main()
