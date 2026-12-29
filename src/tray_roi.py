"""在 YOLO 辨識前找出餐盒並排除桌面，只看顏色和邊緣，不限餐盒形狀和方向。右下界不包含在區域內。"""

import cv2
import numpy as np


def find_tray(image, *, min_area=0.05, margin=0.05):
    """以照片最外圈的桌面為樣本，把餐盒和桌面分開。分不出來時回傳 None。"""
    h, w = image.shape[:2]
    scale = 160 / max(h, w)
    if min(h, w) * scale < 16:
        return None
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    kernel = np.ones((3, 3), np.uint8)
    blurred = cv2.GaussianBlur(small, (3, 3), 0)
    edges = np.maximum.reduce([cv2.Canny(channel, 25, 75) for channel in cv2.split(blurred)])
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    # 從照片外往內填色，填得到的是桌面。餐盒超出畫面時，盒內的紋理會擋住填色。
    padded = cv2.copyMakeBorder(edges, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(padded, None, (0, 0), 128)
    labels = np.where(padded[1:-1, 1:-1] == 128, cv2.GC_BGD, cv2.GC_PR_FGD).astype(np.uint8)
    # 只有最外圈 2 像素確定是桌面，其餘交給 GrabCut 依顏色判斷。
    labels[2:-2, 2:-2] = cv2.GC_PR_FGD
    if not (labels == cv2.GC_BGD).any():
        return None
    cv2.setRNGSeed(0)  # 同一張圖每次都得到相同範圍
    cv2.grabCut(small, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 1,
                cv2.GC_INIT_WITH_MASK)
    tray = (labels == cv2.GC_PR_FGD).astype(np.uint8)
    tray = cv2.morphologyEx(tray, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    stats = cv2.connectedComponentsWithStats(tray)[2][1:]
    if not len(stats) or stats[:, cv2.CC_STAT_AREA].max() < min_area * sw * sh:
        return None
    # 飯和配菜可能分開裝，保留所有夠大的區塊，忽略桌上的小東西。
    areas = stats[:, cv2.CC_STAT_AREA]
    stats = stats[areas >= 0.15 * areas.max()]
    x, y = stats[:, :2].min(axis=0)
    right, bottom = (stats[:, :2] + stats[:, 2:4]).max(axis=0)
    # 保留盒緣，避免縮圖取整誤差切到食物。
    dx, dy = (right - x) * margin, (bottom - y) * margin
    roi = (max(0, int((x - dx) * w / sw)), max(0, int((y - dy) * h / sh)),
           min(w, int(np.ceil((right + dx) * w / sw))),
           min(h, int(np.ceil((bottom + dy) * h / sh))))
    return roi if roi != (0, 0, w, h) else None


def touches_edge(items, roi):
    """食物距離裁切邊界不到 2% 時回傳 True，代表食物可能沒有完整入鏡。"""
    x, y, right, bottom = roi
    dx, dy = 0.02 * (right - x), 0.02 * (bottom - y)
    return any(a < x + dx or b < y + dy or c > right - dx or d > bottom - dy
               for a, b, c, d in (item["coords"] for item in items))


def restore_coordinates(items, image, bounds):
    """將裁切範圍內的框、遮罩及切片映回原圖，不縮放面積。"""
    x, y, right, bottom = bounds
    h, w = image.shape[:2]
    # 餐盒以外補黑色，讓遮罩跟原圖一樣大。
    padding = ((y, h - bottom), (x, w - right))
    for item in items:
        # 例如裁切起點在原圖右方 20 像素，小圖的 x=5 就是原圖的 x=25。
        item["bbox"] = [v + start for v, start in zip(item["bbox"], (x, y, x, y))]
        a, b, c, d = item["coords"] = tuple(
            v + start for v, start in zip(item["coords"], (x, y, x, y)))
        item["raw_mask"] = np.pad(item["raw_mask"], padding)
        item["mask"] = np.pad(item["mask"], padding)
        item["roi"] = image[b:d, a:c]
        item["binary"] = item["mask"][b:d, a:c]
    return items
