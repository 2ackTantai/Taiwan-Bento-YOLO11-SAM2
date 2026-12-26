import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src import yolo_detect
from src.compare import compare, draw_comparison, measure, order_corners, read_image, rectify_tray
from src.tray_roi import find_tray

COLORS = {"rice_staple": (250, 250, 250), "meat": (20, 40, 120), "vegetable": (30, 140, 30)}


def draw_tray(foods):
    """畫出 600 × 400 的餐盒。foods 是每類食物的寬度，高度固定 200。"""
    noise = np.random.default_rng(3).integers(0, 25, (800, 1000, 3), dtype=np.uint8)
    image = noise + np.uint8(60)
    image[200:600, 200:800] = noise[200:600, 200:800] + np.uint8(170)
    for index, (label, width) in enumerate(foods.items()):
        x = 230 + 190 * index
        image[300:500, x:x + width] = COLORS[label]
    return image


def fake_segment(frame, detections, resolve_overlap=True):
    return detections


def fake_detect(frame):
    """依顏色找出食物，取代 YOLO 和 SAM2，測試時不需要顯示卡。"""
    items = []
    for label, color in COLORS.items():
        mask = (np.abs(frame.astype(int) - color).max(axis=2) < 30).astype(np.uint8) * 255
        area = cv2.countNonZero(mask)
        if area < 200:
            continue
        x, y, w, h = cv2.boundingRect(mask)
        coords = (x, y, x + w, y + h)
        items.append(dict(label=label, conf=0.9, idx=len(items) + 1, bbox=list(coords),
                          coords=coords, status="ok", sam_score=0.95, raw_mask=mask, mask=mask,
                          raw_area_px=area, area_px=area, binary=mask[y:y + h, x:x + w]))
    return items


class CompareTests(unittest.TestCase):
    def setUp(self):
        segmenter = type("Segmenter", (), {"segment_foods": staticmethod(fake_segment)})
        for target, value in (("src.main.detect_foods", fake_detect),
                              ("src.main.get_segmenter", lambda: segmenter)):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.full = draw_tray(dict(rice_staple=160, meat=160, vegetable=160))
        self.left = draw_tray(dict(rice_staple=48, meat=80, vegetable=160))

    def check(self, result, expected, delta=3):
        self.assertEqual(result["status"], "OK", result)
        for label, percent in expected.items():
            self.assertAlmostEqual(result["foods"][label]["percent"], percent, delta=delta)

    def test_camera_distance_and_rotation_cancel_out(self):
        expected = dict(rice_staple=30, meat=50, vegetable=100)
        before = measure(self.full)
        self.assertEqual(before["tray"], "auto")
        for angle, scale in [(0, 1), (0, 0.8), (3, 0.9), (-3, 1.2)]:
            with self.subTest(angle=angle, scale=scale):
                matrix = cv2.getRotationMatrix2D((500, 400), angle, scale)
                photo = cv2.warpAffine(self.left, matrix, (1000, 800), borderValue=(70, 70, 70))
                after = measure(photo, expected=())
                self.assertEqual(after["tray"], "auto")
                self.check(compare(before, after), expected)

    def test_manual_corners_correct_perspective(self):
        source = np.float32([[200, 200], [800, 200], [800, 600], [200, 600]])
        tilted = np.float32([[300, 250], [700, 250], [850, 650], [150, 650]])
        photo = cv2.warpPerspective(self.left, cv2.getPerspectiveTransform(source, tilted),
                                    (1000, 800), borderValue=(70, 70, 70))
        # 點選順序打亂也要得到相同結果。
        after = measure(photo, corners=tilted[[2, 0, 3, 1]], expected=())
        self.check(compare(measure(self.full), after), dict(rice_staple=30, meat=50, vegetable=100))

    def test_missing_food_needs_confirmation(self):
        before = measure(self.full)
        after = measure(draw_tray(dict(rice_staple=48)), expected=())
        result = compare(before, after)
        self.assertEqual(result["status"], "REVIEW")
        self.assertIsNone(result["foods"]["meat"]["percent"])
        self.check(compare(before, after, eaten=("meat", "vegetable")),
                   dict(rice_staple=30, meat=0, vegetable=0))

    def test_empty_tray(self):
        before = measure(self.full)
        after = measure(draw_tray({}), expected=())
        self.assertEqual(compare(before, after)["status"], "REVIEW")
        self.check(compare(before, after, eaten=COLORS), dict.fromkeys(COLORS, 0))

    def test_unusable_inputs_are_flagged(self):
        before = measure(self.full)
        # 餐後反而變多。
        result = compare(measure(self.left), before)
        self.assertGreater(result["foods"]["rice_staple"]["percent"], 110)
        self.assertEqual(result["status"], "REVIEW")
        # 沒有餐盒就沒有比例尺，不能給百分比。
        with patch("src.compare.find_tray", return_value=None):
            result = compare(before, measure(self.left, expected=()))
        self.assertEqual(result["status"], "REVIEW")
        self.assertIsNone(result["foods"]["meat"]["percent"])
        # 餐後才出現的類別。
        partial = measure(draw_tray(dict(rice_staple=160)), expected=["rice_staple"])
        self.assertEqual(compare(partial, measure(self.left, expected=()))["status"], "REVIEW")
        # 餐前缺少預期的食物。
        self.assertEqual(compare(measure(draw_tray(dict(rice_staple=160))), partial)["status"],
                         "REVIEW")

    def test_detected_food_without_area_is_not_zero_percent(self):
        after = measure(self.left, expected=())
        after["areas"]["meat"] = 0
        result = compare(measure(self.full), after)
        self.assertIsNone(result["foods"]["meat"]["percent"])
        self.assertEqual(result["status"], "REVIEW")

    def test_fixed_camera(self):
        before = measure(self.full, fixed_camera=True)
        self.check(compare(before, measure(self.left, fixed_camera=True, expected=())),
                   dict(rice_staple=30, meat=50, vegetable=100), delta=1)
        small = cv2.resize(self.left, None, fx=0.5, fy=0.5)
        result = compare(before, measure(small, fixed_camera=True, expected=()))
        self.assertEqual(result["status"], "REVIEW")

    def test_geometry_helpers(self):
        with self.assertRaises(ValueError):
            order_corners([[0, 0], [100, 0], [100, 0], [0, 0]])
        big = cv2.resize(self.full, None, fx=4, fy=4)
        frame, box, area = rectify_tray(big, find_tray(big, corners=True))
        self.assertLessEqual(max(frame.shape[:2]), 1800)
        self.assertEqual(area, (box[2] - box[0]) * (box[3] - box[1]))

    def test_output_image_and_chinese_path(self):
        before = measure(self.full)
        after = measure(self.left, expected=())
        canvas = draw_comparison(before, after, compare(before, after))
        self.assertEqual(canvas.shape[1], 1800)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "餐前.png"
            cv2.imencode(".png", self.full)[1].tofile(str(path))
            self.assertEqual(read_image(path).shape, self.full.shape)

    def test_model_can_be_replaced(self):
        original = yolo_detect.WEIGHTS_PATH
        self.addCleanup(yolo_detect.set_model, original)
        other = original.with_name("bento_v7.pt")
        yolo_detect.set_model(other)
        self.assertEqual(yolo_detect.WEIGHTS_PATH, other)
        with self.assertRaises(FileNotFoundError):
            yolo_detect.set_model("missing.pt")


if __name__ == "__main__":
    unittest.main()
