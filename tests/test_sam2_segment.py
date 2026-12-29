import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sam2_segment import SAM2Segmenter, resize_for_display
from src.sam2_segment import draw_detections_with_area, finalize_masks
from src.visualization import build_roi_binary_montage, fit_canvas
from tests.preview import launch, preview


class Sam2Tests(unittest.TestCase):
    @patch("src.sam2_segment.SAM2Predictor")
    def test_mask_and_area(self, predictor):
        predictor.return_value.return_value = [
            SimpleNamespace(masks=torch.ones((1, 10, 10)), boxes=None)
        ]
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        detection = {"label": "egg", "conf": 0.9, "bbox": [2, 2, 8, 8]}
        result, = SAM2Segmenter(device="cpu").segment_foods(image, [detection])
        self.assertEqual(result["area_px"], 36)
        self.assertEqual(result["binary"].shape, (6, 6))
        self.assertEqual(cv2.countNonZero(result["mask"]), 36)
        predictor.return_value.reset_image.assert_called_once()

    @patch("src.sam2_segment.SAM2Predictor")
    def test_no_detections(self, predictor):
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        self.assertEqual(SAM2Segmenter(device="cpu").segment_foods(image, []), [])
        predictor.return_value.set_image.assert_not_called()

    def test_overlap_goes_to_smaller_food(self):
        image = np.zeros((10, 10, 3), np.uint8)

        def item(idx, label, conf, right):
            mask = np.zeros((10, 10), np.uint8)
            mask[:, :right] = 255
            return dict(idx=idx, label=label, conf=conf, sam_score=0.9, status="ok",
                        coords=(0, 0, 10, 10), raw_mask=mask, raw_area_px=10 * right)

        meat, rice = finalize_masks(image, [item(1, "meat", 0.9, 8), item(2, "rice_staple", 0.5, 3)])
        self.assertEqual((meat["area_px"], rice["area_px"]), (50, 30))
        # 面積相同時，信心度高的優先。
        low, high = finalize_masks(image, [item(1, "meat", 0.5, 4), item(2, "egg", 0.9, 4)])
        self.assertEqual((low["area_px"], high["area_px"]), (0, 40))


def select_boxes(image):
    display = resize_for_display(image)

    sx = image.shape[1] / display.shape[1]
    sy = image.shape[0] / display.shape[0]

    print("請使用滑鼠框選食物")
    print("Enter 或空白鍵：確認選取")
    print("Esc：完成所有框選")

    rois = cv2.selectROIs(
        "Select Food Regions",
        display,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    return [
        [x * sx, y * sy, (x + w) * sx, (y + h) * sy]
        for x, y, w, h in rois if w > 0 and h > 0
    ]


def run_demo(image, args):
    boxes = args.bbox or select_boxes(image)
    if not boxes:
        return
    segmenter = SAM2Segmenter()

    def render(overlap):
        # 使用同一次推論的原始遮罩，比較扣除重疊前後的面積。
        items = finalize_masks(image, [item.copy() for item in raw], bool(overlap))
        for item in items:
            print(f"#{item['idx']} | SAM {item['sam_score']} | {item['area_px']} px² "
                  f"| 扣除 {item['overlap_removed_px']} px² | {item['status']}")
        overlay = draw_detections_with_area(image, items)
        montage = build_roi_binary_montage(items, max_cols=1, cell_w=440)
        if montage is None:
            return resize_for_display(overlay)
        return np.hstack([fit_canvas(overlay, 800, 600, cv2.INTER_AREA),
                          fit_canvas(montage, 440, 600, cv2.INTER_NEAREST)])

    while boxes:
        detections = [{"label": "object", "conf": 0.0, "bbox": box} for box in boxes]
        raw = segmenter.segment_foods(image, detections, resolve_overlap=False)
        if not preview("SAM2 | R: reselect", [("Remove overlap", 0, 1)], render,
                       args.no_gui, reselect=True):
            break
        boxes = select_boxes(image)


if __name__ == "__main__":
    launch(run_demo, sam=True)
