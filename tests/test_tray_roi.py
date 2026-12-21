import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.main import process_image
from src.visualization import fit_canvas
from src.tray_roi import find_tray
from tests.preview import launch, preview


class TrayTests(unittest.TestCase):
    def test_centered_tray_with_margin(self):
        image = np.zeros((960, 1280, 3), np.uint8)
        cv2.rectangle(image, (200, 140), (1060, 740), (255, 255, 255), 8)
        x, y, right, bottom = find_tray(image)
        self.assertTrue(0 < x < 200 and 0 < y < 140)
        self.assertTrue(1060 < right < 1280 and 740 < bottom < 960)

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
    def render(area, fill, margin):
        bounds = find_tray(image, min_area=area / 100, rectangularity=fill / 100,
                           margin=margin / 100)
        marked = image.copy()
        crop = image
        status = "No crop - full image"
        if bounds:
            x, y, right, bottom = bounds
            crop = image[y:bottom, x:right]
            cv2.rectangle(marked, (x, y), (right - 1, bottom - 1), (0, 255, 255),
                          max(2, image.shape[1] // 300))
            status = f"ROI {right - x} x {bottom - y}"
        print(f"area={area}% fill={fill}% margin={margin}% | {status} | {bounds}")
        panels = [fit_canvas(frame, 600, 480, cv2.INTER_AREA) for frame in (marked, crop)]
        canvas = cv2.copyMakeBorder(np.hstack(panels), 40, 0, 0, 0, cv2.BORDER_CONSTANT)
        for x, text in [(12, "Original + bounds"), (612, status)]:
            cv2.putText(canvas, text, (x, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 255), 2, cv2.LINE_AA)
        return canvas

    preview("Tray ROI", [("Min area %", 18, 100), ("Rectangularity %", 86, 100),
                         ("Margin %", 5, 30)], render, args.no_gui)


if __name__ == "__main__":
    launch(run_demo)
