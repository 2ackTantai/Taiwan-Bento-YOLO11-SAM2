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

        items = [
            dict(det, idx=i, coords=clip_bbox(det["bbox"], image.shape))
            for i, det in enumerate(detections, 1)
        ]
        valid = []
        for item in items:
            x1, y1, x2, y2 = item["coords"]
            if x2 > x1 and y2 > y1:
                valid.append(item)
            else:
                self._store_mask(item, image.shape[:2], status="invalid_bbox")

        if valid:
            try:
                self.predictor.set_image(image)
                # 限制每批框數，避免大量全尺寸遮罩同時占用記憶體。
                for start in range(0, len(valid), 16):
                    self._segment_batch(valid[start:start + 16], image.shape[:2])
            finally:
                self.predictor.reset_image()
        return finalize_masks(image, items, resolve_overlap)

    def _segment_batch(self, items, shape):
        result = self.predictor(bboxes=[list(item["coords"]) for item in items])[0]
        masks = result.masks
        # SAM2 可能濾掉低分遮罩。數量不符時逐框確認，避免錯配。
        if masks is None or len(masks) != len(items):
            if len(items) > 1:
                for item in items:
                    self._segment_batch([item], shape)
                return
            if masks is None or not len(masks):
                self._store_mask(items[0], shape)
                return

        scores = result.boxes.conf.detach().cpu().tolist() if result.boxes is not None else []
        candidates = masks.data.detach().cpu().numpy()
        if candidates.shape[1:] != shape:
            raise RuntimeError(f"SAM mask shape {candidates.shape[1:]} != original {shape}")
        if len(scores) != len(candidates):
            scores = [None] * len(candidates)
        for i, item in enumerate(items):
            if len(items) == 1 and scores[0] is not None:
                i = int(np.argmax(scores))
            self._store_mask(item, shape, candidates[i], scores[i])

    @staticmethod
    def _store_mask(item, shape, candidate=None, score=None, status="no_mask"):
        mask = np.zeros(shape, dtype=np.uint8)
        area = 0
        if candidate is not None:
            x1, y1, x2, y2 = item["coords"]
            region = mask[y1:y2, x1:x2]
            region[:] = (candidate[y1:y2, x1:x2] > 0.5) * np.uint8(255)
            area = cv2.countNonZero(region)
            status = "ok"
            if area < MIN_AREA:
                region.fill(0)
                area = 0
                status = "too_small"
        item.update(raw_mask=mask, raw_area_px=area, sam_score=score, status=status)


def _overlap_priority(item):
    """非飯類先分配。組內依 SAM 分數、YOLO 信心度由高到低，平手時編號小的優先。"""
    is_rice = item["label"] == "rice_staple"
    score = item["sam_score"] if item["sam_score"] is not None else -1
    return is_rice, -score, -item["conf"], item["idx"]


def finalize_masks(image, items, resolve_overlap=True):
    """分配重疊像素，計算面積，並裁出每個框的彩色圖與黑白遮罩。"""
    if resolve_overlap:
        claimed = np.zeros(image.shape[:2], dtype=np.uint8)
    for item in sorted(items, key=_overlap_priority) if resolve_overlap else items:
        x1, y1, x2, y2 = item["coords"]
        mask = item["raw_mask"]
        binary = mask[y1:y2, x1:x2]
        area = item["raw_area_px"]
        if resolve_overlap and area:
            taken = claimed[y1:y2, x1:x2]
            mask = np.zeros_like(mask)
            binary = mask[y1:y2, x1:x2]
            cv2.subtract(item["raw_mask"][y1:y2, x1:x2], taken, dst=binary)
            taken |= binary
            area = cv2.countNonZero(binary)
        box_area = max(0, x2 - x1) * max(0, y2 - y1)
        item.update(
            mask=mask,
            area_px=area,
            box_area_px=box_area,
            ratio=100 * area / box_area if box_area else 0.0,  # 食物占該框的百分比
            overlap_removed_px=item["raw_area_px"] - area,
            roi=image[y1:y2, x1:x2],
            binary=binary,
        )
        if item["status"] == "ok" and area == 0:
            item["status"] = "fully_overlapped"

    # 分配優先順序只影響像素歸屬，輸出仍依原始編號排列。
    return items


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
        x1, y1, x2, y2 = item["coords"]
        if x2 <= x1 or y2 <= y1:
            continue
        # 只在框內混色與找輪廓，再換回原圖座標。
        roi = canvas[y1:y2, x1:x2]
        mask = item["binary"]
        foreground = mask > 0
        roi[foreground] = (0.6 * roi[foreground] + 0.4 * np.array(color)).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
                                       offset=(x1, y1))
        cv2.drawContours(canvas, contours, -1, color, thickness)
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
