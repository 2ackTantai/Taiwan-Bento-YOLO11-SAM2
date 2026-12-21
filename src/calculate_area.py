"""用 OpenCV 的顏色和亮度估算食物面積。主程式另外使用 SAM2 分割。"""

import cv2
import numpy as np


if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DEFAULT_IMAGE as DEFAULT_TEST_IMAGE

USE_OTSU = True
THRESH_VALUE = 120
BLUR_KERNEL = 5
MORPH_KERNEL = 3

# ROI 邊界微調與連通元件篩選設定
INSET_RATIO = 0.02            # 稍微內縮即可，避免切掉邊緣食物
MIN_COMPONENT_RATIO = 0.015   # 單一有效區塊最小佔 ROI 比例
KEEP_NEAR_CENTER_MULTI = True # 是否保留多個靠近中心的主體區塊（避免被紋理切碎）

# 飯類（rice_staple）HSV 設定（放寬陰影 V 與微偏色 S，避免漏算或 0px）
EXCLUDE_LABELS_FOR_RICE = ("meat", "egg")
RICE_S_MIN = 0
RICE_S_MAX = 155
RICE_V_MIN = 55
RICE_V_MAX = 255


def crop_roi(
    image: np.ndarray,
    bbox: list[float],
    inset_ratio: float = INSET_RATIO,
) -> tuple[np.ndarray | None, tuple[int, int, int, int]]:
    """依邊界框安全裁切出原圖中的 ROI 區域，並可適度往內縮以減少邊界干擾。"""
    img_h, img_w = image.shape[:2]
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])

    if inset_ratio > 0:
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        dx = bw * inset_ratio
        dy = bh * inset_ratio
        # 左右或上下都要內縮，所以要扣掉兩邊的寬度。太小的框就維持原樣。
        if bw - 2 * dx >= 4 and bh - 2 * dy >= 4:
            x1 += dx
            y1 += dy
            x2 -= dx
            y2 -= dy

    ix1 = max(0, min(img_w - 1, int(np.floor(x1))))
    iy1 = max(0, min(img_h - 1, int(np.floor(y1))))
    ix2 = max(0, min(img_w, int(np.ceil(x2))))
    iy2 = max(0, min(img_h, int(np.ceil(y2))))

    if ix2 <= ix1 or iy2 <= iy1:
        return None, (ix1, iy1, ix2, iy2)

    return image[iy1:iy2, ix1:ix2].copy(), (ix1, iy1, ix2, iy2)


def build_exclude_mask_for_roi(
    roi_shape: tuple[int, int],
    roi_coords: tuple[int, int, int, int],
    other_items: list[dict] | None,
    exclude_labels: tuple[str, ...] = EXCLUDE_LABELS_FOR_RICE,
) -> np.ndarray:
    """建立 ROI 大小的排除遮罩（255 表示保留，0 表示排除指定類別區域）。"""
    roi_h, roi_w = roi_shape[:2]
    keep_mask = np.full((roi_h, roi_w), 255, dtype=np.uint8)
    if not other_items or not exclude_labels:
        return keep_mask

    rx1, ry1, rx2, ry2 = roi_coords
    for other in other_items:
        if other.get("label") not in exclude_labels:
            continue

        ox1, oy1, ox2, oy2 = [int(round(v)) for v in other["bbox"]]
        # 先找兩個框相交的部分，再減掉裁切起點，換成小圖上的位置。
        ix1 = max(rx1, ox1) - rx1
        iy1 = max(ry1, oy1) - ry1
        ix2 = min(rx2, ox2) - rx1
        iy2 = min(ry2, oy2) - ry1

        if ix2 > ix1 and iy2 > iy1:
            keep_mask[iy1:iy2, ix1:ix2] = 0

    return keep_mask


def refine_component_mask(
    binary_mask: np.ndarray,
    min_area_ratio: float = MIN_COMPONENT_RATIO,
    keep_multi_near_center: bool = KEEP_NEAR_CENTER_MULTI,
) -> np.ndarray:
    """把相連的白色像素分組，優先保留較大、靠近中心的區塊。"""
    if binary_mask is None or binary_mask.size == 0:
        return binary_mask

    h, w = binary_mask.shape[:2]
    total_area = h * w
    min_area = max(20, int(total_area * min_area_ratio))

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    if num_labels <= 1:
        return np.zeros_like(binary_mask)

    cx, cy = w / 2.0, h / 2.0
    max_dist = max(np.hypot(cx, cy), 1e-6)

    candidates = []
    # 編號 0 是背景，從 1 開始才是白色區塊。
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue

        mx, my = centroids[label_id]
        norm_dist = np.hypot(mx - cx, my - cy) / max_dist
        # 面積越大、越靠近中心，越可能是想找的食物。
        score = area * max(0.2, 1.0 - 0.5 * norm_dist)
        candidates.append((label_id, area, norm_dist, score))

    if not candidates:
        return np.zeros_like(binary_mask)

    candidates.sort(key=lambda item: item[3], reverse=True)
    refined = np.zeros_like(binary_mask)

    if keep_multi_near_center:
        # 保留最高分主體，以及與中心距離不算太遠且有一定大小的區塊
        best_area = candidates[0][1]
        for label_id, area, norm_dist, _ in candidates:
            if norm_dist <= 0.65 and area >= max(min_area, int(best_area * 0.15)):
                refined[labels == label_id] = 255
        if cv2.countNonZero(refined) == 0:
            refined[labels == candidates[0][0]] = 255
    else:
        refined[labels == candidates[0][0]] = 255

    return refined


def segment_by_label(roi: np.ndarray, label: str, keep_mask: np.ndarray) -> np.ndarray:
    """依食物種類挑選顏色或亮度，產生白色代表食物的黑白圖。"""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # H 代表顏色種類，S 代表顏色濃淡，V 代表亮度。
    h_ch, s_ch, v_ch = cv2.split(hsv)

    if label == "rice_staple":
        mask = cv2.inRange(s_ch, RICE_S_MIN, RICE_S_MAX) & cv2.inRange(v_ch, RICE_V_MIN, RICE_V_MAX)
        mask = cv2.bitwise_and(mask, keep_mask)
        # 先閉運算接起米粒縫隙，再做輕微開運算去噪點
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=1)
        return refine_component_mask(mask, min_area_ratio=0.01, keep_multi_near_center=True)

    if label == "vegetable":
        # 綠色蔬菜在 OpenCV HSV 中 H 約 25~95，且有一定飽和度與亮度；
        # 若為淺色菜葉（如高麗菜），也納入低飽和亮色區域
        green_mask = (
            cv2.inRange(h_ch, 22, 95)
            & cv2.inRange(s_ch, 35, 255)
            & cv2.inRange(v_ch, 40, 255)
        )
        light_leaf_mask = cv2.inRange(s_ch, 0, 55) & cv2.inRange(v_ch, 110, 255)
        mask = cv2.bitwise_or(green_mask, light_leaf_mask)
        mask = cv2.bitwise_and(mask, keep_mask)

        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=1)
        return refine_component_mask(mask, min_area_ratio=0.015, keep_multi_near_center=True)

    if label == "meat":
        # 炸排骨/肉類偏暖棕、橘紅、深褐（H 約 0~30 或 160~180），搭配較強閉運算補炸粉紋理
        warm_low = cv2.inRange(h_ch, 0, 32) & cv2.inRange(s_ch, 30, 255) & cv2.inRange(v_ch, 35, 255)
        warm_high = cv2.inRange(h_ch, 160, 180) & cv2.inRange(s_ch, 30, 255) & cv2.inRange(v_ch, 35, 255)
        mask = cv2.bitwise_or(warm_low, warm_high)
        mask = cv2.bitwise_and(mask, keep_mask)

        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=1)
        return refine_component_mask(mask, min_area_ratio=0.02, keep_multi_near_center=True)

    # 其他類別（如 egg 或未指定類別）：灰階門檻 + 形態學修補
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if BLUR_KERNEL and BLUR_KERNEL >= 3 and BLUR_KERNEL % 2 == 1:
        gray = cv2.GaussianBlur(gray, (BLUR_KERNEL, BLUR_KERNEL), 0)

    # 開啟時由圖片亮度自動決定黑白分界，關閉時使用固定值。
    if USE_OTSU:
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(gray, THRESH_VALUE, 255, cv2.THRESH_BINARY)

    mask = cv2.bitwise_and(mask, keep_mask)
    if MORPH_KERNEL and MORPH_KERNEL >= 3 and MORPH_KERNEL % 2 == 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_KERNEL, MORPH_KERNEL))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    return refine_component_mask(mask, min_area_ratio=0.02, keep_multi_near_center=False)


def calculate_roi_area(
    image: np.ndarray,
    bbox: list[float],
    label: str = "",
    other_items: list[dict] | None = None,
    claimed_mask: np.ndarray | None = None,
    update_claimed: bool = False,
) -> dict:
    """從食物框裁出小圖，回傳食物面積、占比、小圖和黑白遮罩。"""
    roi, coords = crop_roi(image, bbox)
    if roi is None or roi.size == 0:
        return {
            "area_px": 0,
            "box_area_px": 0,
            "ratio": 0.0,
            "coords": coords,
            "roi": None,
            "binary": None,
        }

    box_area_px = roi.shape[0] * roi.shape[1]
    keep_mask = build_exclude_mask_for_roi(roi.shape, coords, other_items)
    binary = segment_by_label(roi, label=label, keep_mask=keep_mask)

    # 如果有記錄已計算的像素，先把它們從這一份食物扣掉。
    if claimed_mask is not None and claimed_mask.shape[:2] == image.shape[:2]:
        rx1, ry1, rx2, ry2 = coords
        claimed_roi = claimed_mask[ry1:ry2, rx1:rx2]
        if claimed_roi.shape == binary.shape:
            binary = cv2.bitwise_and(binary, cv2.bitwise_not(claimed_roi))
            if update_claimed:
                claimed_mask[ry1:ry2, rx1:rx2] = cv2.bitwise_or(claimed_roi, binary)

    area_px = int(cv2.countNonZero(binary))
    # 占比的分母是裁切框面積。這個百分比不能直接當成剩食率。
    ratio = (area_px / box_area_px * 100.0) if box_area_px > 0 else 0.0

    return {
        "area_px": area_px,
        "box_area_px": box_area_px,
        "ratio": ratio,
        "coords": coords,
        "roi": roi,
        "binary": binary,
    }


def draw_detections_with_area(image: np.ndarray, items: list[dict]) -> np.ndarray:
    """在原圖上繪製框線、類別、信心度與面積。"""
    canvas = image.copy()
    for item in items:
        x1, y1, x2, y2 = [int(round(v)) for v in item["bbox"]]
        text = f"{item['label']} {item['conf']:.2f} | {item['area_px']}px"

        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 2)
        text_y = y1 - 8 if y1 - 8 > 20 else y1 + 22
        cv2.putText(
            canvas,
            text,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )
    return canvas


def resize_for_display(img: np.ndarray, max_w: int = 1280, max_h: int = 800) -> np.ndarray:
    """等比例縮放顯示畫面。"""
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return img
    scale = min(max_w / w, max_h / h, 1.0)
    return cv2.resize(img, (int(w * scale), int(h * scale))) if scale < 1.0 else img


def _standalone_run():
    """單獨執行 calculate_area.py 時的測試流程。"""
    image = cv2.imread(str(DEFAULT_TEST_IMAGE))
    if image is None:
        raise ValueError(f"無法讀取測試圖片：{DEFAULT_TEST_IMAGE}")

    h, w = image.shape[:2]
    # 測試時直接取圖片中央的長方形，沒有先用 YOLO 找白飯。
    sample_bbox = [w * 0.25, h * 0.25, w * 0.75, h * 0.75]
    info = calculate_roi_area(image, sample_bbox, label="rice_staple")

    print(
        f"[calculate_area 單獨測試] 座標 {info['coords']} "
        f"-> 面積：{info['area_px']} px² ({info['ratio']:.1f}%)"
    )

    if info["roi"] is not None and info["binary"] is not None:
        bin_bgr = cv2.cvtColor(info["binary"], cv2.COLOR_GRAY2BGR)
        combined = np.hstack((info["roi"], bin_bgr))
        cv2.imshow("Standalone ROI | Binary", resize_for_display(combined, 1000, 500))
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    _standalone_run()