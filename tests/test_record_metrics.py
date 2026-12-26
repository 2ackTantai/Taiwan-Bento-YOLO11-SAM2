import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from src import record_metrics as rm


class RecordMetricsTests(unittest.TestCase):
    def test_correct_class_wins_over_higher_scoring_wrong_class(self):
        box = (0, 0, 10, 10)
        egg, veg = (*box, 0.2, 3.0), (*box, 0.8, 2.0)
        self.assertEqual(rm.seen_as(box, 3, [veg, egg]), (3, 0.2))
        self.assertEqual(rm.seen_as(box, 3, [veg]), (2, 0.8))
        self.assertEqual(rm.seen_as(box, 3, [(20, 20, 30, 30, 0.9, 3.0)]), (None, 0.0))

    def test_split_counts_egg_seen_as_vegetable(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for kind in ("images", "labels"):
                (root / "test" / kind).mkdir(parents=True)
            cv2.imwrite(str(root / "test/images/a.png"), np.zeros((100, 100, 3), np.uint8))
            (root / "test/labels/a.txt").write_text("3 .2 .2 .2 .2\n3 .8 .8 .2 .2\n0 .5 .5 .1 .1\n")
            model = MagicMock()
            model.val.return_value.box = SimpleNamespace(
                ap_class_index=[0, 3], class_result=lambda i: (0, 0, 0.5, 0.25))
            found = [(10, 10, 30, 30, 0.8, 2.0), (70, 70, 90, 90, 0.9, 3.0)]
            with patch.object(rm, "predict", return_value=found):
                rows = {r["label"]: r for r in rm.evaluate_split(model, root, "test")}
        egg = rows["egg"]
        self.assertEqual((egg["tp"], egg["fp"], egg["fn"], egg["objects"]), (1, 0, 1, 2))
        self.assertEqual((egg["seen_as_egg"], egg["seen_as_vegetable"]), (1, 1))
        self.assertEqual(rows["vegetable"]["fp"], 1)
        self.assertEqual(rows["vegetable"]["ap50"], "")
        self.assertEqual(rows["rice_staple"]["seen_as_missed"], 1)

    def test_append_keeps_history_and_rejects_new_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "m.csv"
            rm.append_rows(path, [dict(a=1)])
            rm.append_rows(path, [dict(a=2)])
            self.assertEqual(path.read_text().split(), ["a", "1", "2"])
            with self.assertRaises(ValueError):
                rm.append_rows(path, [dict(b=1)])


if __name__ == "__main__":
    unittest.main()
