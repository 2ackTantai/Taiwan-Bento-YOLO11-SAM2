import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.main import analyze_image, process_image
from src.visualization import fit_canvas
from src.tray_roi import find_tray
from tests.preview import launch, preview


class TrayTests(unittest.TestCase):
    def test_finds_any_shape_and_direction(self):
        shapes = {
            "upright": cv2.boxPoints(((640, 480), (600, 400), 0)),
            "rotated": cv2.boxPoints(((640, 480), (600, 400), 35)),
            "tilted": np.float32([[450, 250], [830, 250], [980, 700], [300, 700]]),
            "round": cv2.ellipse2Poly((640, 480), (260, 260), 0, 0, 360, 5),
            "cut off": np.float32([[-90, 300], [400, 300], [400, 700], [-90, 700]]),
        }
        rng = np.random.default_rng(0)
        for name, points in shapes.items():
            with self.subTest(name):
                points = points.astype(np.int32)
                image = np.full((960, 1280, 3), (90, 130, 170), np.uint8)
                cv2.fillConvexPoly(image, points, (240, 240, 240))
                # 盒內放深淺不一的色塊，模擬食物紋理。
                food = np.zeros(image.shape[:2], np.uint8)
                cv2.fillConvexPoly(food, points, 255)
                blocks = rng.integers(0, 255, (24, 32, 3), np.uint8)
                blocks = cv2.resize(blocks, (1280, 960), interpolation=cv2.INTER_NEAREST)
                food = cv2.erode(food, np.ones((41, 41), np.uint8))
                image[food > 0] = blocks[food > 0]
                x, y, right, bottom = find_tray(image)
                left, top = points.min(axis=0).clip(0)
                far_x, far_y = points.max(axis=0)
                self.assertTrue(left - 60 <= x <= left and top - 60 <= y <= top)
                self.assertTrue(far_x <= right <= far_x + 60 and far_y <= bottom <= far_y + 60)

    def test_food_at_edge_needs_review(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        for coords, tray in [((0, 20, 50, 60), "cut_off"), ((20, 20, 60, 100), "cut_off"),
                             ((20, 20, 60, 60), "auto")]:
            mask = np.zeros((100, 100), np.uint8)
            item = dict(label="egg", conf=0.9, status="ok", sam_score=0.9, coords=coords,
                        raw_mask=mask, mask=mask, raw_area_px=100, area_px=100)
            with (patch("src.main.find_tray", return_value=(0, 0, 100, 100)),
                  patch("src.main.process_image", return_value=[item])):
                _, report = analyze_image(frame, expected=["egg"])
            self.assertEqual(report["tray"], tray)

    def test_no_outline_uses_full_frame(self):
        image = np.zeros((100, 150, 3), np.uint8)
        with patch("src.main.detect_foods", return_value=[]) as detect:
            self.assertEqual(process_image(image), [])
            self.assertIs(detect.call_args.args[0], image)

    def test_reject_invalid_bounds(self):
        image = np.zeros((100, 150, 3), np.uint8)
        for roi in [(-1, 0, 50, 20), (50, 0, 40, 20), (0, 0, 151, 100)]:
            with self.assertRaises(ValueError):
                process_image(image, roi=roi)

    def test_both_models_use_crop_and_results_use_original_coordinates(self):
        image = np.zeros((100, 150, 3), np.uint8)
        raw = np.zeros((40, 50), np.uint8)
        raw[1:8, 2:9] = 255
        mask = raw.copy()
        mask[1] = 0
        item = dict(bbox=[2.2, 1.1, 8.8, 7.5], coords=(2, 1, 9, 8),
                    raw_mask=raw, mask=mask, area_px=42)
        with (
            patch("src.main.detect_foods", return_value=[item]) as detect,
            patch("src.main.get_segmenter") as segmenter,
        ):
            segment = segmenter.return_value.segment_foods
            segment.return_value = [item]
            result, = process_image(image, roi=(20, 30, 70, 70))
            frame = detect.call_args.args[0]
            self.assertEqual(frame.shape, (40, 50, 3))
            self.assertIs(segment.call_args.args[0], frame)
        self.assertEqual(result["coords"], (22, 31, 29, 38))
        np.testing.assert_allclose(result["bbox"], [22.2, 31.1, 28.8, 37.5])
        self.assertEqual(result["mask"].shape, image.shape[:2])
        self.assertEqual(cv2.countNonZero(result["raw_mask"]), 49)
        self.assertEqual(cv2.countNonZero(result["binary"]), 42)
        self.assertTrue(np.shares_memory(result["roi"], image))


def run_demo(image, args):
    def render(area, margin):
        bounds = find_tray(image, min_area=area / 100, margin=margin / 100)
        marked = image.copy()
        crop = image
        status = "No crop - full image"
        if bounds:
            x, y, right, bottom = bounds
            crop = image[y:bottom, x:right]
            cv2.rectangle(marked, (x, y), (right - 1, bottom - 1), (0, 255, 255),
                          max(2, image.shape[1] // 300))
            status = f"ROI {right - x} x {bottom - y}"
        print(f"area={area}% margin={margin}% | {status} | {bounds}")
        panels = [fit_canvas(frame, 600, 480, cv2.INTER_AREA) for frame in (marked, crop)]
        canvas = cv2.copyMakeBorder(np.hstack(panels), 40, 0, 0, 0, cv2.BORDER_CONSTANT)
        for x, text in [(12, "Original + bounds"), (612, status)]:
            cv2.putText(canvas, text, (x, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 255), 2, cv2.LINE_AA)
        return canvas

    preview("Tray ROI", [("Min area %", 5, 100), ("Margin %", 5, 30)], render, args.no_gui)


if __name__ == "__main__":
    launch(run_demo)
