import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import yaml

from src.dataset import prepare_data_yaml
from src.label_leftovers import label_photo, save_photo


class SupplementTests(unittest.TestCase):
    def test_extra_paths_are_training_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "clean"
            extra = Path(folder) / "extra"
            for split in ("train", "valid", "test"):
                (root / split / "images").mkdir(parents=True)
            (extra / "train/images").mkdir(parents=True)
            yaml_path = prepare_data_yaml(root, supplement=extra)
            data = yaml.safe_load(yaml_path.read_text(encoding="utf8"))
            self.assertEqual(data["train"], [(p.resolve() / "train/images").as_posix()
                                             for p in (root, extra)])
            self.assertEqual(data["val"], "valid/images")
            self.assertEqual(data["test"], "test/images")
            self.assertFalse((root / "resolved_data.yaml").exists())

    @patch("cv2.imshow")
    @patch("cv2.getWindowProperty", return_value=1)
    @patch("cv2.selectROI", return_value=(20, 10, 40, 20))
    def test_manual_labels_empty_and_skip(self, *_):
        image = np.zeros((100, 200, 3), np.uint8)
        with patch("cv2.waitKey", side_effect=map(ord, "1u3s")):
            labels = label_photo(image)
        self.assertEqual(list(map(float, labels.split())), [3, .2, .2, .2, .2])
        with patch("cv2.waitKey", return_value=ord("e")):
            self.assertEqual(label_photo(image), "")
        with patch("cv2.waitKey", return_value=27):
            self.assertIsNone(label_photo(image))
        with tempfile.TemporaryDirectory() as folder:
            data = cv2.imencode(".png", image)[1].tobytes()
            photo = save_photo(data, labels, Path(folder))
            with self.assertRaises(FileExistsError):
                save_photo(data, "", Path(folder))
            label = Path(folder) / "labels" / (photo.stem + ".txt")
            self.assertEqual(label.read_text(encoding="ascii"), labels)
