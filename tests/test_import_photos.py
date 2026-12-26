import tempfile
import unittest
from pathlib import Path

from src import import_photos as ip
from src.clean_dataset import Sample
from src.config import EXPECTED_NAMES, IMPORT_CLASSES
from tests.test_clean_dataset import add


class ImportPhotosTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.mapping = ip.load_mapping(IMPORT_CLASSES)

    def export(self, names):
        (self.dir / "data.yaml").write_text(f"names: {names}\n")

    def test_labels_are_remapped_and_mixed_dishes_excluded(self):
        self.export(["Braised egg", "black_rice", "fried tofu", "curry", "Fried Rice"])
        polygon = "1 .1 .1 .3 .1 .3 .3 .1 .3\n"
        add(self.dir, "train", "good", "0 .5 .5 .2 .2\n2 .8 .8 .1 .1\n" + polygon, 1)
        add(self.dir, "train", "curry", "0 .5 .5 .2 .2\n3 .8 .8 .1 .1\n", 2)
        add(self.dir, "valid", "no_focus", "4 .5 .5 .2 .2\n", 3)
        add(self.dir, "valid", "broken", "0 .5 .5 .2 .2\n0 .95 .5 .2 .2\n", 4)
        samples, skipped = ip.read_export(self.dir, self.mapping, {"braised egg", "black rice"})
        self.assertEqual([s.image.stem for s in samples], ["good"])
        self.assertEqual([EXPECTED_NAMES[b[0]] for b in samples[0].boxes], ["egg", "rice_staple"])
        self.assertEqual(sum(skipped.values()), 3)

    def test_unknown_class_is_reported(self):
        self.export(["mystery dish"])
        with self.assertRaisesRegex(ValueError, "mystery dish"):
            ip.read_export(self.dir, self.mapping, set())

    def test_known_photos_are_skipped_and_versions_stay_together(self):
        add(self.dir, "old", "a", "", 100)
        add(self.dir, "new", "copy_of_a", "", 100, quality=60)
        for i in range(30):
            for version in ("aa", "bb"):
                add(self.dir, "new", f"meal{i}_jpg.rf.{version}", "", 2 * i + (version == "bb"))
        load = lambda split: [Sample("import", p) for p in sorted((self.dir / split / "images").iterdir())]
        kept, duplicates = ip.assign_splits(load("new"), load("old"))
        self.assertEqual(duplicates, 1)
        names = {split: [ip.source_name(s.image.stem) for s in kept if s.split == split]
                 for split in ("train", "test")}
        self.assertTrue(names["train"] and names["test"])
        self.assertFalse(set(names["train"]) & set(names["test"]))
        self.assertEqual(len(names["test"]), len(set(names["test"])))
        again, _ = ip.assign_splits(load("new"), load("old"))
        self.assertEqual([(s.split, s.image) for s in again], [(s.split, s.image) for s in kept])


if __name__ == "__main__":
    unittest.main()
