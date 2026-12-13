import cv2
import numpy as np

from sam2_segment import (
    draw_detections_with_area,
    resize_for_display,
    summarize_areas,
)


def fit_canvas(img, target_w, target_h, interp):
    canvas = np.zeros(
        (target_h, target_w, 3), dtype=np.uint8
    )

    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)

    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))

    resized = cv2.resize(
        img, (nw, nh), interpolation=interp
    )

    x = (target_w - nw) // 2
    y = (target_h - nh) // 2

    canvas[y:y + nh, x:x + nw] = resized

    return canvas


def build_roi_binary_montage(
    items, max_cols=2, cell_w=360, cell_h=220
):
    cards = []
    header_h = 28
    half_w = cell_w // 2

    for item in items:
        roi = item.get("roi")
        binary = item.get("binary")

        if roi is None or roi.size == 0:
            continue

        if binary is None or binary.size == 0:
            continue

        binary_bgr = cv2.cvtColor(
            binary, cv2.COLOR_GRAY2BGR
        )

        left = fit_canvas(
            roi, half_w, cell_h, cv2.INTER_AREA
        )

        right = fit_canvas(
            binary_bgr,
            cell_w - half_w,
            cell_h,
            cv2.INTER_NEAREST
        )

        card = np.zeros(
            (cell_h + header_h, cell_w, 3),
            dtype=np.uint8
        )

        card[header_h:] = np.hstack((left, right))

        title = (
            f"#{item['idx']} {item['label']} "
            f"| {item['area_px']}px"
        )

        cv2.putText(
            card, title, (8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0, 255, 255), 1,
            cv2.LINE_AA
        )

        cards.append(card)

    if not cards:
        return None

    rows = []

    for i in range(0, len(cards), max_cols):
        row = cards[i:i + max_cols]

        while len(row) < max_cols:
            row.append(np.zeros_like(cards[0]))

        rows.append(np.hstack(row))

    return np.vstack(rows)


def print_results(items, resolve_overlap=True):
    print("\n個別食物面積：")

    for item in items:
        score = item["sam_score"]
        score_text = (
            f"{score:.3f}" if score is not None
            else "N/A"
        )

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

    summary = summarize_areas(items)

    for label, area in summary.items():
        print(f"  {label}: {area:,} px²")

    if resolve_overlap:
        print(f"\n食物總面積：{sum(summary.values()):,} px²")
    else:
        print("注意：不同類別仍可能重疊。")


def show_results(image, items, show_montage=True):
    annotated = draw_detections_with_area(image, items)

    cv2.imshow(
        "YOLO11 + SAM2 Segmentation",
        resize_for_display(annotated, 1280, 800)
    )

    if show_montage and items:
        montage = build_roi_binary_montage(items)

        if montage is not None:
            cv2.imshow(
                "Cropped ROI | SAM2 Binary Mask",
                resize_for_display(montage, 1280, 800)
            )

    print("\n按任意鍵關閉視窗...")

    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.waitKey(1)