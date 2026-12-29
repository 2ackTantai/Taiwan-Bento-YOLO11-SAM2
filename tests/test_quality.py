import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.main import analyze_image
from src.quality import check_quality
from src.tune_v9 import match, metrics


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.random.default_rng(4).integers(40, 200, (80, 80, 3), dtype=np.uint8)
        mask = np.zeros((80, 80), np.uint8)
        mask[10:20, 10:20] = 255
        self.egg = dict(label="egg", conf=0.98, status="ok", sam_score=0.98,
                        raw_mask=mask, mask=mask, raw_area_px=100, area_px=100)

    def test_only_expected_classes_required(self):
        result = check_quality(self.frame, [self.egg], "manual", ["egg"])
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["auto_areas"], {"egg": 100})
        report = check_quality(self.frame, [self.egg], "auto")
        self.assertTrue(report["issues"]["meat"])
        self.assertIsNone(report["auto_areas"])

    def test_same_food_with_two_labels_needs_review(self):
        rice = dict(self.egg, label="rice_staple", area_px=0, status="fully_overlapped",
                    mask=np.zeros_like(self.egg["mask"]))
        report = check_quality(self.frame, [self.egg, rice], "auto", ["egg", "rice_staple"])
        self.assertEqual(report["overlap_fractions"], [1, 1])
        self.assertTrue(report["warnings"]["egg"])
        self.assertTrue(report["issues"]["rice_staple"])
        self.assertIsNone(report["auto_areas"])

    def test_small_food_that_keeps_its_overlap_only_warns(self):
        raw = np.zeros((80, 80), np.uint8)
        raw[10:60, 10:20] = 255
        meat = dict(self.egg, label="meat", raw_mask=raw, raw_area_px=500, area_px=400,
                    mask=np.where(self.egg["mask"], 0, raw).astype(np.uint8))
        report = check_quality(self.frame, [self.egg, meat], "auto", ["egg", "meat"])
        self.assertEqual(report["cross_class_overlap"], [1, 0.2])
        self.assertEqual(report["status"], "WARNING")
        self.assertEqual(report["auto_areas"], {"egg": 100, "meat": 400})

    def test_same_class_duplicate_has_no_extra_area(self):
        duplicate = dict(self.egg, area_px=0, status="fully_overlapped",
                         mask=np.zeros_like(self.egg["mask"]))
        report = check_quality(self.frame, [self.egg, duplicate], "auto", ["egg"])
        self.assertEqual(report["status"], "WARNING")
        self.assertEqual(report["same_class_overlap"], [1, 1])
        self.assertEqual(report["cross_class_overlap"], [0, 0])
        self.assertEqual(report["auto_areas"], {"egg": 100})

    def test_cross_class_boundaries(self):
        for shared, status in [(14, "PASS"), (15, "WARNING"), (35, "WARNING"), (36, "REVIEW")]:
            with self.subTest(shared=shared):
                mask = np.zeros_like(self.egg["mask"])
                mask.flat[np.flatnonzero(self.egg["mask"])[:shared]] = 255
                mask.flat[:100-shared] = 255
                rice = dict(self.egg, label="rice_staple", raw_mask=mask,
                            mask=np.where(self.egg["mask"], 0, mask), area_px=100-shared)
                report = check_quality(self.frame, [self.egg, rice], "auto", ["egg", "rice_staple"])
                self.assertEqual(report["status"], status)
                self.assertEqual(report["auto_areas"] is None, status == "REVIEW")

    def test_warning_cannot_override_blockers(self):
        egg = dict(self.egg, conf=0.37)
        for count, tray, status in [(1, "auto", "WARNING"), (2, "auto", "WARNING"),
                                    (3, "auto", "REVIEW"), (1, "missing", "REVIEW"),
                                    (1, "cut_off", "REVIEW")]:
            report = check_quality(self.frame, [egg]*count, tray, ["egg"])
            self.assertEqual(report["status"], status)
            self.assertEqual(report["auto_areas"] is None, status == "REVIEW")

    def test_uncertain_masks_and_detection_scores(self):
        for change in [dict(conf=0.01), dict(sam_score=None), dict(sam_score=0.5),
                       dict(area_px=0, status="too_small")]:
            with self.subTest(change=change):
                report = check_quality(self.frame, [dict(self.egg, **change)], "auto", ["egg"])
                self.assertTrue(report["issues"]["egg"])
                self.assertIsNone(report["auto_areas"])

    @patch("src.main.process_image")
    @patch("src.main.find_tray", return_value=None)
    def test_unsafe_frames_block_automatic_areas(self, find, process):
        process.return_value = [self.egg]
        for mode in ("auto", None):
            _, report = analyze_image(self.frame, roi=mode, expected=["egg"])
            self.assertIsNone(report["auto_areas"])
        find.assert_called_once()
        for brightness in (0, 128, 255):
            _, report = analyze_image(np.full_like(self.frame, brightness),
                                      roi=(0, 0, 80, 80), expected=["egg"])
            self.assertTrue(report["image"]["issues"])
            self.assertEqual(report["status"], "REVIEW")
        process.return_value = []
        _, report = analyze_image(self.frame, roi=(0, 0, 80, 80))
        self.assertIsNone(report["auto_areas"])


class SweepTests(unittest.TestCase):
    def test_one_to_one_matching_by_confidence_and_class(self):
        truth = [[(0, 0, 10, 10)], []]
        boxes = [[0, 0, 10, 10, 0.3, 0], [0, 0, 10, 10, 0.9, 1],
                 [0, 0, 5, 10, 0.8, 0]]
        self.assertEqual(list(match(boxes, truth)),
                         [(1, 0.9, False), (0, 0.8, True), (0, 0.3, False)])
        self.assertEqual(metrics([3, 1, 2])["miss_rate"], 0.4)
        self.assertAlmostEqual(metrics([3, 1, 2])["f1"], 2/3)


if __name__ == "__main__":
    unittest.main()
