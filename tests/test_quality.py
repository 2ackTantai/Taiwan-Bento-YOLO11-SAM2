import unittest
from unittest.mock import patch

import numpy as np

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

    def test_raw_masks_flag_even_the_higher_priority_item(self):
        rice = dict(self.egg, label="rice_staple", area_px=0, status="fully_overlapped",
                    mask=np.zeros_like(self.egg["mask"]))
        report = check_quality(self.frame, [self.egg, rice], "auto", ["egg", "rice_staple"])
        self.assertEqual(report["overlap_fractions"], [1, 1])
        self.assertTrue(report["issues"]["egg"])
        self.assertIsNone(report["auto_areas"])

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
        egg = dict(self.egg, conf=0.17)
        for count, tray, status in [(1, "auto", "WARNING"), (2, "auto", "WARNING"),
                                    (3, "auto", "REVIEW"), (1, "missing", "WARNING")]:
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
    def test_full_frame_without_egg_is_valid(self, find, process):
        items = []
        for index, label in enumerate(("rice_staple", "meat", "vegetable")):
            mask = np.roll(self.egg["mask"], index * 15, axis=1)
            items.append(dict(self.egg, label=label, mask=mask, raw_mask=mask))
        process.return_value = items
        for mode in ("auto", None):
            _, report = analyze_image(self.frame, roi=mode)
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["auto_areas"], {"rice_staple": 100, "meat": 100, "vegetable": 100})
        find.assert_called_once()
        _, report = analyze_image(self.frame, roi=None, expected=["egg"])
        self.assertEqual(report["status"], "REVIEW")
        self.assertTrue(report["issues"]["egg"])

    @patch("src.main.process_image")
    def test_unsafe_frames_block_automatic_areas(self, process):
        process.return_value = [self.egg]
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
