"""用 YOLO 的食物框引導 SAM2 分割，再計算各食物占用的像素數。"""

from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.models.sam import SAM2Predictor


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE = PROJECT_DIR / "img" / "img.png"
MODEL_PATH = str(PROJECT_DIR / "weights" / "sam2.1_t.pt")
SAM_CONF = 0.05  # SAM2 的信心度門檻，與 YOLO 偵測門檻分開設定
MIN_AREA = 20    # 處理重疊前，少於 20 個像素的遮罩視為雜訊


def clip_bbox(bbox, shape):
    """將 YOLO 浮點座標向外取整，並限制在圖片範圍內。"""
    h, w = shape[:2]
    x1, y1, x2, y2 = bbox
    # 右下角是切片的終點，不包含在範圍內，因此可以等於寬或高。
    return (
        max(0, min(w, int(np.floor(x1)))),
        max(0, min(h, int(np.floor(y1)))),
        max(0, min(w, int(np.ceil(x2)))),
        max(0, min(h, int(np.ceil(y2)))),
    )


class SAM2Segmenter:
    def __init__(self, model_path=MODEL_PATH, device=None):
        """建立一次預測器，後續可用同一個物件處理多張圖片。"""
        if device is None:
            device = 0 if torch.cuda.is_available() else "cpu"
        self.device = device
        self.predictor = SAM2Predictor(overrides={
            "model": str(model_path),
            "task": "segment",
            "mode": "predict",
            "imgsz": 1024,
            "conf": SAM_CONF,
            "device": device,
            "save": False,
            "verbose": False,
        })

    def segment_foods(self, image, detections, resolve_overlap=True):
        """輸入 OpenCV 的 BGR 原圖和 YOLO 偵測清單，依原順序回傳每個框的結果。"""
        if not detections:
            return []

        items = []
        self.predictor.reset_image()
        try:
            # 1. 整張圖只提取一次特徵，所有食物框共用。
            self.predictor.set_image(image)
            for idx, det in enumerate(detections, start=1):
                # 2. 逐框分割。保留 YOLO 的 label、conf、bbox，方便對照原始結果。
                coords = clip_bbox(det["bbox"], image.shape)
                mask, score, status = self._segment_box(coords, image.shape[:2])
                items.append({
                    **det,
                    "idx": idx,
                    "coords": coords,
                    "sam_score": score,
                    "status": status,
                    "raw_mask": mask,
                    "raw_area_px": cv2.countNonZero(mask),
                })
        finally:
            # 即使推論出錯，也要清除本張圖的特徵，以免影響下一張。
            self.predictor.reset_image()

        # 3. 等所有框都分割完，才有足夠資訊決定重疊像素歸誰。
        return finalize_masks(image, items, resolve_overlap)

    def _segment_box(self, coords, shape):
        """分割一個框，回傳與原圖同大小的黑白遮罩、SAM 分數和狀態。"""
        x1, y1, x2, y2 = coords
        mask = np.zeros(shape, dtype=np.uint8)
        if x2 <= x1 or y2 <= y1:
            return mask, None, "invalid_bbox"

        result = self.predictor(bboxes=[list(coords)])[0]
        if result.masks is None or len(result.masks.data) == 0:
            return mask, None, "no_mask"

        # 有多張候選遮罩時選最高分。分數無法一一對應時沿用第一張。
        candidates = result.masks.data.detach().cpu().numpy()
        index, score = 0, None
        if result.boxes is not None:
            scores = result.boxes.conf.detach().cpu().numpy()
            if len(scores) == len(candidates):
                index = int(np.argmax(scores))
                score = float(scores[index])

        candidate = candidates[index]
        if candidate.shape != shape:
            raise RuntimeError(
                f"SAM mask shape {candidate.shape} != original {shape}; check Ultralytics version."
            )

        # NumPy 先取列(y)再取欄(x)。只填框內的食物像素，避免延伸到隔壁菜格。
        # 白色 255 代表食物，黑色 0 代表背景。
        region = candidate[y1:y2, x1:x2]
        mask[y1:y2, x1:x2] = (region > 0.5).astype(np.uint8) * 255
        if cv2.countNonZero(mask) < MIN_AREA:
            mask.fill(0)
            return mask, score, "too_small"
        return mask, score, "ok"


def _overlap_priority(item):
    """非飯類先分配。組內依 SAM 分數、YOLO 信心度由高到低，平手時編號小的優先。"""
    is_rice = item["label"] == "rice_staple"
    score = item["sam_score"] if item["sam_score"] is not None else -1
    return is_rice, -score, -item["conf"], item["idx"]


def finalize_masks(image, items, resolve_overlap=True):
    """分配重疊像素，計算面積，並裁出每個框的彩色圖與黑白遮罩。"""
    claimed = np.zeros(image.shape[:2], dtype=np.uint8)
    for item in sorted(items, key=_overlap_priority):
        mask = item["raw_mask"].copy()
        if resolve_overlap:
            # 已分給其他食物的像素不能重複計算。保留 raw_mask 供前後比較。
            mask[claimed > 0] = 0
            claimed |= mask

        x1, y1, x2, y2 = item["coords"]
        area = cv2.countNonZero(mask)
        box_area = max(0, x2 - x1) * max(0, y2 - y1)
        item.update(
            mask=mask,
            area_px=area,
            box_area_px=box_area,
            ratio=100 * area / box_area if box_area else 0.0,  # 食物占該框的百分比
            overlap_removed_px=item["raw_area_px"] - area,
            roi=image[y1:y2, x1:x2].copy(),
            binary=mask[y1:y2, x1:x2].copy(),
        )
        if item["status"] == "ok" and area == 0:
            item["status"] = "fully_overlapped"

    # 分配優先順序只影響像素歸屬，輸出仍依原始編號排列。
    return sorted(items, key=lambda item: item["idx"])


def summarize_areas(items):
    """合併同類食物的遮罩再計數，避免同一類的重疊像素被算兩次。"""
    masks = {}
    for item in items:
        label = item["label"]
        if label in masks:
            masks[label] |= item["mask"]
        else:
            masks[label] = item["mask"].copy()
    return {label: cv2.countNonZero(mask) for label, mask in masks.items()}


# 以下函式供 visualization.py 顯示結果使用，不影響分割和面積計算。
def resize_for_display(image, max_w=1280, max_h=800, interp=cv2.INTER_AREA):
    """等比例縮小過大的圖片，小圖保持原尺寸。"""
    h, w = image.shape[:2]
    scale = min(max_w / w, max_h / h)
    if scale >= 1:
        return image.copy()

    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, size, interpolation=interp)


# OpenCV 顏色順序為藍、綠、紅（BGR）。
COLORS = {
    "rice_staple": (230, 180, 60),
    "meat": (30, 100, 250),
    "egg": (0, 220, 255),
    "vegetable": (70, 220, 70),
}


def draw_detections_with_area(image, items):
    """在原圖副本上疊加半透明遮罩、輪廓、偵測框和面積。"""
    canvas = image.copy()
    h, w = canvas.shape[:2]
    # 補償大圖縮到 1280 × 800 視窗時的比例，讓框線與文字仍然清楚。
    scale = max(1, w / 1280, h / 800)
    thickness = round(2 * scale)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_size = 0.62 * scale
    labels = []
    for item in items:
        color = COLORS.get(item["label"], (220, 100, 220))
        mask = item["mask"]
        # 食物範圍保留 60% 原圖顏色，混入 40% 類別顏色。
        foreground = mask > 0
        canvas[foreground] = (0.6 * canvas[foreground] + 0.4 * np.array(color)).astype(np.uint8)
        contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, color, thickness)

        x1, y1, x2, y2 = item["coords"]
        if x2 <= x1 or y2 <= y1:
            continue
        # 畫框包含終點，所以右下角要減 1，與切片範圍一致。
        cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), color, thickness)
        text = f"#{item['idx']} {item['label']} {item['conf']:.2f} | {item['area_px']}px"
        labels.append((x1, y1, text, color))

    # 最後畫文字，避免被其他遮罩蓋住。
    occupied = []
    for x1, y1, text, color in labels:
        (tw, th), baseline = cv2.getTextSize(text, font, font_size, thickness)
        x = max(thickness, min(x1, w - tw - thickness))
        step = th + baseline + 2 * thickness
        y = max(th + thickness, y1 - baseline - thickness)
        # 相鄰框的標籤若重疊，往下錯開一行。
        while y + step + baseline < h and any(
            x < right and x + tw > left and abs(y - prev_y) < step
            for left, right, prev_y in occupied
        ):
            y += step
        occupied.append((x, x + tw, y))
        # 只將文字下方的背景調暗，保留底下的食物細節。
        background = canvas[y - th - thickness:y + baseline, x - thickness:x + tw + thickness]
        background[:] = background * 0.35
        cv2.putText(canvas, text, (x, y), font, font_size, color, thickness, cv2.LINE_AA)
    return canvas
