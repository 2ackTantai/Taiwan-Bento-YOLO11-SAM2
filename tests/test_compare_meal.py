"""測試餐前餐後的面積比較。"""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

if __name__ == "__main__" and not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.compare_meal import compare_areas, measure, remaining_text, reuse_roi


class CompareMealTests(unittest.TestCase):
    def test_same_class_is_summed_and_photo_size_cancels_out(self):
        measured = []
        for scale in (1, 3):
            first = np.zeros((100 * scale, 100 * scale), np.uint8)
            second = first.copy()
            first[:20 * scale, :20 * scale] = 255
            second[30 * scale:40 * scale, :20 * scale] = 255
            items = [{"label": "vegetable", "mask": mask} for mask in (first, second)]
            for item in items:
                item["coords"] = (10, 10, 20, 20)
            with patch("src.compare_meal.cv2.imread", return_value=first), \
                    patch("src.compare_meal.find_tray", return_value=(0, 0, 80 * scale, 50 * scale)), \
                    patch("src.compare_meal.analyze_image", return_value=(items, {})):
                measured.append(measure(Path("x.jpg")))
        (before, before_tray, *_), (after, after_tray, *_) = measured
        rows = compare_areas(before, after, before_tray / after_tray)
        self.assertEqual(rows, {"vegetable": (600, 600, 0, "")})

    def test_missing_tray_uses_whole_photo_and_needs_review(self):
        with patch("src.compare_meal.cv2.imread", return_value=np.zeros((9, 9, 3), np.uint8)), \
                patch("src.compare_meal.find_tray", return_value=None), \
                patch("src.compare_meal.analyze_image", return_value=([], {"status": "PASS"})) as analyze:
            _, tray_area, report, _ = measure(Path("x.jpg"))
        self.assertEqual(analyze.call_args.kwargs["roi"], (0, 0, 9, 9))
        self.assertEqual((tray_area, report["status"], report["tray"]), (81, "REVIEW", "missing"))

    def test_roi_is_reused_only_when_tray_stays(self):
        before = (100, 100, 900, 700), (800, 1000)
        self.assertEqual(reuse_roi((204, 196, 1800, 1400), (1600, 2000), *before), (200, 200, 1800, 1400))
        for roi, shape in (((300, 100, 1000, 700), (800, 1000)),   # 餐盒移動
                           ((180, 160, 820, 640), (800, 1000)),    # 拍攝距離變遠
                           ((100, 100, 900, 700), (1000, 1000))):  # 照片比例不同
            self.assertIsNone(reuse_roi(roi, shape, *before))

    def test_food_at_reused_edge_needs_review(self):
        image = np.zeros((100, 100, 3), np.uint8)
        item = {"label": "meat", "mask": np.full((100, 100), 255, np.uint8), "coords": (10, 40, 50, 60)}
        with patch("src.compare_meal.cv2.imread", return_value=image), \
                patch("src.compare_meal.find_tray", return_value=(11, 10, 90, 90)), \
                patch("src.compare_meal.analyze_image",
                      return_value=([item], {"status": "PASS", "auto_areas": {}})) as analyze:
            report = measure(Path("x.jpg"), before=(image, [], (10, 10, 90, 90)))[2]
        self.assertEqual(analyze.call_args.kwargs["roi"], (10, 10, 90, 90))
        self.assertTrue(report["reused_roi"])
        self.assertEqual(report["status"], "REVIEW")
        self.assertIsNone(report["auto_areas"])

    def test_only_reliable_classes_get_an_eaten_area(self):
        rows = compare_areas({"meat": 200, "vegetable": 100, "egg": 100},
                             {"meat": 100, "vegetable": 400, "rice_staple": 100}, 0.5)
        self.assertEqual(rows["meat"], (200, 50, 150, ""))
        for label in ("rice_staple", "egg", "vegetable"):
            self.assertIsNone(rows[label][2])
            self.assertTrue(rows[label][3])
        self.assertEqual(compare_areas({}, {}, 1), {})

    def test_rice_includes_meat_in_both_photos(self):
        rows = compare_areas({"rice_staple": 100, "meat": 400},
                             {"rice_staple": 600, "meat": 200}, 0.5)
        self.assertEqual(rows["rice_staple"], (500, 400, 100, ""))
        self.assertEqual(rows["meat"], (400, 100, 300, ""))

    def test_remaining_percentage(self):
        self.assertEqual(remaining_text(200, 150), "25%")
        self.assertEqual(remaining_text(200, 0), "100%")
        self.assertEqual(remaining_text(0, None), "N/A")

    def test_small_growth_counts_as_untouched(self):
        self.assertEqual(compare_areas({"meat": 1000}, {"meat": 1040}, 1)["meat"][2], 0)
        self.assertIsNone(compare_areas({"meat": 1000}, {"meat": 1060}, 1)["meat"][2])


if __name__ == "__main__":
    unittest.main()
