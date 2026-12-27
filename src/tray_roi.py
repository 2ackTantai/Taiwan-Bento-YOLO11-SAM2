"""定位單一矩形餐盒。座標使用原圖像素，右下界不包含在區域內。"""

import cv2
import numpy as np


def find_tray(image, *, min_area=0.18, rectangularity=0.86, margin=0.05):
    """從縮圖尋找大型、接近矩形且包含畫面中心的外框，無把握時回傳 None。"""
    h, w = image.shape[:2]
    # 先縮小圖片找餐盒，減少要檢查的像素。最後再換回原圖座標。
    scale = 800 / max(h, w, 800)
    if min(h, w) * scale < 16:
        return None
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    kernel = np.ones((5, 5), np.uint8)
    best_area = 0
    result = None
    # 用三種靈敏度找邊緣，降低光線不同時漏掉盒緣的機會。
    for low in (25, 45, 65):
        edges = cv2.Canny(gray, low, 3 * low)
        # 把邊緣的小缺口接起來，讓程式更容易找到完整的外框。
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area <= best_area or area < min_area * sw * sh:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            # 貼著照片邊界的框可能不完整，先跳過。
            if x <= 1 or y <= 1 or x + bw >= sw - 1 or y + bh >= sh - 1:
                continue
            if not (x < sw / 2 < x + bw and y < sh / 2 < y + bh):
                continue
            # 看輪廓能填滿外接矩形的多少，同時排除過扁或過長的形狀。
            if area / (bw * bh) < rectangularity or not 0.4 <= bw / bh <= 2.5:
                continue
            # 保留盒緣，避免圓角及縮圖取整誤差切到食物。
            dx, dy = bw * margin, bh * margin
            result = (
                max(0, int((x - dx) * w / sw)),
                max(0, int((y - dy) * h / sh)),
                min(w, int(np.ceil((x + bw + dx) * w / sw))),
                min(h, int(np.ceil((y + bh + dy) * h / sh))),
            )
            best_area = area
    return result if result != (0, 0, w, h) else None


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
