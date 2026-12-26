"""將 YOLO 和 SAM2 的結果印到終端機，並顯示整張便當圖與逐項分割對照圖。"""

import cv2
import numpy as np

from .sam2_segment import (
    draw_detections_with_area,
    resize_for_display,
    summarize_areas,
)


def fit_canvas(img, target_w, target_h, interp):
    """等比例縮放圖片，置中放到指定大小的黑色畫布上。"""
    h, w = img.shape[:2]
    # 選較小的縮放倍率，讓寬和高都放得下，避免裁掉食物。
    scale = min(target_w / w, target_h / h)
    width = max(1, round(w * scale))
    height = max(1, round(h * scale))

    # 將剩餘空間平分到兩側。NumPy 切片順序是先列 (y)、再欄 (x)。
    x = (target_w - width) // 2
    y = (target_h - height) // 2
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    # 長寬使用同一個縮放比例，避免把食物拉長或壓扁。
    resized = cv2.resize(img, (width, height), interpolation=interp)
    canvas[y:y + height, x:x + width] = resized[..., None] if resized.ndim == 2 else resized
    return canvas


def build_roi_binary_montage(items, max_cols=2, cell_w=360, cell_h=220):
    """每格左邊放彩色裁切圖 (ROI)，右邊放 SAM2 黑白遮罩。沒有可顯示的圖片時回傳 None。"""
    # 無效偵測框可能產生空圖片。全黑但有尺寸的遮罩仍要顯示，方便檢查分割結果。
    valid_items = []
    for item in items:
        roi = item.get("roi")
        binary = item.get("binary")
        if roi is not None and roi.size and binary is not None and binary.size:
            valid_items.append(item)

    if not valid_items:
        return None

    # 一次建立整張拼圖。最後一列沒填滿的格子會自然保留黑底。
    header_h = 34
    card_h = header_h + cell_h
    half_w = cell_w // 2
    rows = (len(valid_items) + max_cols - 1) // max_cols
    montage = np.zeros((rows * card_h, max_cols * cell_w, 3), dtype=np.uint8)

    for index, item in enumerate(valid_items):
        # 商是列號，餘數是欄號。card 是拼圖的一部分，直接寫入就能更新整張圖。
        row, col = divmod(index, max_cols)
        y, x = row * card_h, col * cell_w
        card = montage[y:y + card_h, x:x + cell_w]

        card[header_h:, :half_w] = fit_canvas(item["roi"], half_w, cell_h, cv2.INTER_AREA)
        card[header_h:, half_w:] = fit_canvas(
            item["binary"], cell_w - half_w, cell_h, cv2.INTER_NEAREST
        )

        title = f"#{item['idx']} {item['label']} | {item['area_px']}px"
        cv2.putText(
            card, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX,
            0.65, (0, 255, 255), 2, cv2.LINE_AA,
        )

    return montage


def print_results(items, resolve_overlap=True):
    """先列出每個偵測框的結果，再依食物類別統計面積。"""
    print("\n個別食物面積：")
    for item in items:
        score = item["sam_score"]
        score_text = f"{score:.3f}" if score is not None else "N/A"
        if "initial_area_px" in item:
            print(f"#{item['idx']} SAM2 補點重試 | 分數 {item['initial_sam_score']:.3f} → {score_text}"
                  f" | 去重前面積 {item['initial_area_px']} → {item['raw_area_px']} px²")

        print(
            f"#{item['idx']} {item['label']} | "
            f"YOLO: {item['conf']:.2f} | "
            f"SAM: {score_text} | "
            f"原始面積: {item['raw_area_px']} px² | "
            f"扣除重疊: {item['overlap_removed_px']} px² | "
            f"最終面積: {item['area_px']} px² | "
            f"占比: {item['ratio']:.1f}% | "
            f"狀態: {item['status']}"
        )

    print("\n各類食物遮罩聯集面積：")

    if resolve_overlap:
        # 已分配過的像素互斥，直接累加面積即可。
        summary = {}
        for item in items:
            label = item["label"]
            summary[label] = summary.get(label, 0) + item["area_px"]
    else:
        # 同一類的框可能重疊。先把這些遮罩合成一張，再算白色像素的數量。
        summary = summarize_areas(items)

    for label, area in summary.items():
        print(f"  {label}: {area:,} px²")

    # 只有上游已扣除跨類別重疊時，才可直接加總各類面積。
    if resolve_overlap:
        print(f"\n食物總面積：{sum(summary.values()):,} px²")
    else:
        print("注意：不同類別仍可能重疊。")


def show_results(image, items, show_montage=True):
    """顯示整張偵測結果，並依設定決定是否開啟第二個對照視窗。"""
    # 只縮放顯示用的圖片，面積仍以原圖的像素數計算。
    annotated = draw_detections_with_area(image, items)
    cv2.imshow("YOLO11 + SAM2 Segmentation", resize_for_display(annotated))

    if show_montage and items:
        montage = build_roi_binary_montage(items)
        if montage is not None:
            cv2.imshow("Cropped ROI | SAM2 Binary Mask", resize_for_display(montage))

    print("\n按任意鍵關閉視窗...")
    # 停在結果畫面等按鍵，按下後才會關閉視窗並處理下一張。
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.waitKey(1)  # 讓 OpenCV 處理關閉視窗的事件
