"""Sweep V9 on the clean validation split. Run with python -m src.tune_v9."""

import argparse
import csv
import json
from time import perf_counter

import cv2
import numpy as np
import torch

from .config import (CLASS_THRESHOLDS, CLEAN_DATASET_DIR, EXPECTED_NAMES,
                     INFERENCE_IMGSZ, IOU_THRESHOLD, PROJECT_ROOT)
from .yolo_detect import get_model

OUTPUT = PROJECT_ROOT / "outputs" / "v9_tuning"
SCORES = np.arange(5, 91, 5) / 100
BASELINE = (640, 0.45, [0.25] * 4)


def labels(path, shape):
    h, w = shape[:2]
    truth = [[] for _ in EXPECTED_NAMES]
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        cls, x, y, bw, bh = map(float, line.split())
        if cls not in range(len(truth)) or not (0 < bw <= 1 and 0 < bh <= 1):
            raise ValueError(f"Invalid label in {path}: {line}")
        truth[int(cls)].append(((x - bw/2)*w, (y - bh/2)*h, (x + bw/2)*w, (y + bh/2)*h))
    return truth


def match(boxes, truth):
    """Match predictions by decreasing score to unclaimed same-class boxes at IoU >= 0.5."""
    remaining = [list(group) for group in truth]
    for x, y, r, b, score, cls in sorted(boxes, key=lambda row: -row[4]):
        group = remaining[int(cls)]
        best, index = 0, None
        for j, (gx, gy, gr, gb) in enumerate(group):
            inter = max(0, min(r, gr) - max(x, gx)) * max(0, min(b, gb) - max(y, gy))
            iou = inter / ((r-x)*(b-y) + (gr-gx)*(gb-gy) - inter)
            if iou > best:
                best, index = iou, j
        if best >= 0.5:
            group.pop(index)
        yield int(cls), score, best >= 0.5


def measure(model, files, size, nms, thresholds):
    counts = np.zeros((len(thresholds), len(EXPECTED_NAMES), 3), dtype=int)
    device = 0 if torch.cuda.is_available() else "cpu"

    def predict(image):
        result = model.predict(image, imgsz=size, iou=nms, conf=float(thresholds.min()),
                               device=device, save=False, verbose=False)[0]
        return result.boxes.data.cpu().tolist()

    warmup = cv2.imread(str(files[0]))
    for _ in range(5):
        predict(warmup)
    elapsed = 0
    for path in files:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(path)
        truth = labels(path.parent.parent / "labels" / (path.stem + ".txt"), image.shape)
        start = perf_counter()
        boxes = predict(image)
        elapsed += perf_counter() - start
        counts[:, :, 2] += list(map(len, truth))
        for cls, score, correct in match(boxes, truth):
            keep = score >= thresholds[:, cls]
            counts[:, cls, int(not correct)] += keep
            if correct:
                counts[:, cls, 2] -= keep
    return counts, elapsed * 1000 / len(files)


def metrics(count):
    tp, fp, fn = map(int, count)
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
                f1=2*tp/max(1, 2*tp+fp+fn), miss_rate=fn/max(1, tp+fn))


def rows(size, iou, thresholds, counts, ms):
    for name, threshold, count in zip(EXPECTED_NAMES + ["micro"],
                                      [*thresholds, "mixed" if len(set(thresholds)) > 1 else thresholds[0]],
                                      [*counts, counts.sum(axis=0)]):
        yield dict(imgsz=size, nms_iou=iou, label=name, conf=float(threshold) if threshold != "mixed"
                   else threshold, **metrics(count), ms_per_image=ms)


def save(name, data):
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


def compare_test(model, files):
    """Evaluate fixed profiles only. Never select thresholds from test results."""
    tuned = (INFERENCE_IMGSZ, IOU_THRESHOLD, [CLASS_THRESHOLDS[k] for k in EXPECTED_NAMES])
    print(f"Test images: {len(files)}")
    for profile, (size, iou, scores) in [("baseline", BASELINE), ("configured", tuned)]:
        counts, ms = measure(model, files, size, iou, np.array([scores]))
        print(f"{profile} size={size} nms={iou} conf={scores} {ms:.2f} ms/image")
        print("class         TP    FP    FN   precision   recall       F1     miss")
        for row in rows(size, iou, scores, counts[0], ms):
            print("{label:12} {tp:4} {fp:5} {fn:5} {precision:10.2%} {recall:8.2%}"
                  " {f1:8.2%} {miss_rate:8.2%}".format(**row))
        print(f"Macro F1: {np.mean([metrics(c)['f1'] for c in counts[0]]):.2%}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Compare fixed profiles on test only")
    args = parser.parse_args()
    root = CLEAN_DATASET_DIR / ("test" if args.test else "valid")
    if not args.test and not root.exists():
        root = CLEAN_DATASET_DIR / "val"
    files = sorted(p for p in (root / "images").iterdir()
                   if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"})
    if not files:
        raise ValueError(root)
    model = get_model()
    if list(model.names.values()) != EXPECTED_NAMES:
        raise ValueError(model.names)
    if args.test:
        compare_test(model, files)
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    print(f"Validation images: {len(files)}", flush=True)
    grid, candidates = [], []
    thresholds = np.tile(SCORES[:, None], (1, len(EXPECTED_NAMES)))
    for size in (640, 512, 768):
        for nms in (0.45, 0.35, 0.60):
            counts, ms = measure(model, files, size, nms, thresholds)
            for scores, count in zip(thresholds, counts):
                grid.extend(rows(size, nms, scores, count, ms))
            save("grid.csv", grid)
            best = [max(range(len(SCORES)), key=lambda i: metrics(counts[i, c])["f1"])
                    for c in range(len(EXPECTED_NAMES))]
            selected = counts[best, range(len(best))]
            macro = np.mean([metrics(count)["f1"] for count in selected])
            candidate = (float(macro), size, nms, SCORES[best].tolist())
            candidates.append(candidate)
            print(candidate, round(ms, 2), "ms/image", flush=True)

    macro, size, nms, scores = max(candidates, key=lambda c: c[0])
    comparison = []
    for name, (s, n, conf) in [("baseline", BASELINE), ("tuned", (size, nms, scores))]:
        counts, ms = measure(model, files, s, n, np.array([conf]))
        comparison.extend(dict(profile=name, **row) for row in rows(s, n, conf, counts[0], ms))
        print(comparison[-1], flush=True)
    save("comparison.csv", comparison)
    summary = dict(images=len(files), imgsz=size, nms_iou=nms, macro_f1=macro,
                   thresholds=dict(zip(EXPECTED_NAMES, scores)))
    (OUTPUT / "best.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
