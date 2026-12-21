import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CLASS_THRESHOLDS, IOU_THRESHOLD
from src.sam2_segment import COLORS, resize_for_display
from src.yolo_detect import detect_foods
from tests.preview import launch, preview


class YoloTests(unittest.TestCase):
    @patch("src.yolo_detect.CLASS_THRESHOLDS", {"egg": 0.2, "vegetable": 0.4})
    @patch("src.yolo_detect.get_model")
    def test_class_thresholds_and_manual_override(self, get_model):
        boxes = torch.tensor([[1, 2, 8, 9, 0.3, 0], [0, 0, 5, 5, 0.3, 1]])
        predict = get_model.return_value.predict
        predict.return_value = [SimpleNamespace(boxes=SimpleNamespace(data=boxes),
                                                names={0: "egg", 1: "vegetable"})]
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        self.assertEqual([item["label"] for item in detect_foods(image)], ["egg"])
        self.assertEqual(predict.call_args.kwargs["conf"], 0.2)
        self.assertEqual(len(detect_foods(image, conf=0.25)), 2)

    @patch("src.yolo_detect.get_model")
    def test_detection_format_and_labels(self, get_model):
        rows = torch.tensor([[1, 2, 8, 9, 0.75, 0], [0, 0, 5, 5, 0.5, 1]])
        get_model.return_value.predict.return_value = [SimpleNamespace(
            boxes=SimpleNamespace(data=rows), names={0: "seafood", 1: "soy_tofu"}
        )]
        results = detect_foods(np.zeros((10, 10, 3), dtype=np.uint8))
        self.assertEqual(results, [{"label": "meat", "conf": 0.75, "bbox": [1, 2, 8, 9]}])

    @patch("src.yolo_detect.get_model")
    def test_no_boxes(self, get_model):
        get_model.return_value.predict.return_value = [SimpleNamespace(boxes=None)]
        self.assertEqual(detect_foods(np.zeros((10, 10, 3), dtype=np.uint8)), [])


def run_demo(image, args):
    def render(conf, iou):
        override = conf / 100 if conf else None
        detections = detect_foods(image, conf=override, iou=iou / 100)
        print(f"YOLO conf={override or CLASS_THRESHOLDS} IoU={iou}% | {len(detections)} 個目標")
        canvas = resize_for_display(image, max_h=660)
        sx = canvas.shape[1] / image.shape[1]
        sy = canvas.shape[0] / image.shape[0]
        for det in detections:
            label = det["label"]
            text = f"{label} {det['conf']:.2f}"
            print(text, list(map(round, det["bbox"])))
            color = COLORS.get(label, (220, 100, 220))
            x, y, right, bottom = (round(v * scale) for v, scale in
                                   zip(det["bbox"], (sx, sy, sx, sy)))
            cv2.rectangle(canvas, (x, y), (right, bottom), color, 2)
            pos = (x, max(20, y - 6))
            for ink, thickness in [((0, 0, 0), 4), (color, 2)]:
                cv2.putText(canvas, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            ink, thickness, cv2.LINE_AA)
        return canvas

    preview("YOLO11", [("Confidence % (0 = per class)", 0, 100),
                       ("IoU %", round(IOU_THRESHOLD * 100), 100)], render, args.no_gui)


if __name__ == "__main__":
    launch(run_demo)
