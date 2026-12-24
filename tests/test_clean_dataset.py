import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src import clean_dataset as cd

EGG, VEG = "3 0.5 0.5 0.2 0.2\n", "2 0.5 0.5 0.2 0.2\n"


def add(root, split, stem, labels, seed, quality=95):
    """以固定亂數畫出一張圖，相同 seed 代表同一張原圖。"""
    small = np.random.default_rng(seed).integers(0, 256, (8, 8, 3), np.uint8)
    for kind in ("images", "labels"):
        (root / split / kind).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / split / "images" / f"{stem}.jpg"),
                cv2.resize(small, (160, 160)), [cv2.IMWRITE_JPEG_QUALITY, quality])
    (root / split / "labels" / f"{stem}.txt").write_text(labels)


class CleanDatasetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.source, self.out = self.dir / "bento", self.dir / "clean"
        self.overrides = self.dir / "overrides.csv"
        add(self.source, "train", "a", EGG + EGG, 1)
        add(self.source, "train", "b", VEG, 2)
        add(self.source, "train", "meal_jpg.rf.abc123_0123456789ab", VEG, 3)
        add(self.source, "valid", "c", EGG + VEG, 4)
        # 重新壓縮的 b，以及同一張 Roboflow 原圖的另一個版本。
        add(self.source, "test", "recompressed", VEG, 2, quality=60)
        add(self.source, "test", "meal_jpg.rf.def456_ba9876543210", VEG, 5)

    def build(self, out=None, extras=()):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            cd.build(self.source, out or self.out, extras, self.overrides)
        return log.getvalue()

    def names(self, split):
        return {p.stem for p in (self.out / split / "images").iterdir()}

    def test_leaks_are_removed_from_train_and_boxes_deduplicated(self):
        log = self.build()
        self.assertEqual(self.names("train"), {"a"})
        self.assertEqual(self.names("test"), {"recompressed", "meal_jpg.rf.def456_ba9876543210"})
        self.assertEqual(len((self.out / "train/labels/a.txt").read_text().splitlines()), 1)
        # 類別衝突只回報，兩個框都保留給人工判斷。
        self.assertEqual(len((self.out / "valid/labels/c.txt").read_text().splitlines()), 2)
        self.assertIn("egg / vegetable", log)

    def test_build_is_reproducible_and_verify_finds_changes(self):
        self.build()
        self.build(self.dir / "again")
        self.assertEqual(cd.manifest_rows(self.out), cd.manifest_rows(self.dir / "again"))
        manifest = self.dir / "manifest.csv"
        with contextlib.redirect_stdout(io.StringIO()):
            cd.write_manifest(self.out, manifest)
            self.assertTrue(cd.verify(self.out, manifest))
            label = self.out / "train/labels/a.txt"
            label.write_bytes(label.read_bytes().replace(b"\n", b"\r\n"))
            self.assertTrue(cd.verify(self.out, manifest))
            label.write_text(VEG)
            self.assertFalse(cd.verify(self.out, manifest))

    def test_overrides_fix_labels_and_reject_stale_rows(self):
        header = "image,action,box,from,to\n"
        self.overrides.write_text(header + "c,delete,2,vegetable,\nb,relabel,1,vegetable,egg\na,exclude,,,\n")
        samples = cd.apply_overrides(cd.load_dataset(self.source), self.overrides)
        boxes = {s.image.stem: [b[0] for b in s.boxes] for s in samples}
        self.assertEqual((boxes["b"], boxes["c"]), ([3], [3]))
        self.assertNotIn("a", boxes)
        self.overrides.write_text(header + "b,relabel,1,egg,meat\n")
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse(self.out.exists())

    def test_extra_photos_only_join_train(self):
        add(self.dir, "eggs", "egg_1", EGG, 6)
        add(self.dir, "eggs", "copy_of_valid", EGG, 4)
        self.build(extras=[self.dir / "eggs"])
        self.assertEqual(self.names("train"), {"a", "egg_1"})
        self.assertEqual(self.names("valid"), {"c"})

    def test_extra_sets_keep_their_own_splits(self):
        add(self.dir, "more/train", "t", EGG, 7)
        add(self.dir, "more/test", "u", EGG, 8)
        with contextlib.redirect_stdout(io.StringIO()):
            cd.build(self.source, self.out, [], self.overrides, [self.dir / "more"])
        self.assertIn("t", self.names("train"))
        self.assertIn("u", self.names("test"))

    def test_bad_labels_stop_the_build(self):
        (self.source / "train/labels/a.txt").write_text("3 0.95 0.5 0.2 0.2\n")
        with self.assertRaises(ValueError):
            self.build()


if __name__ == "__main__":
    unittest.main()
