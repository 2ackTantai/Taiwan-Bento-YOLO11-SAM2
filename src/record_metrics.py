"""把模型在各類別的成績追加到 CSV，並重跑已知會認錯的照片。

沒有資料集時只檢查已知錯誤。加上 --split 會另外評估該分組。
"""

import argparse
import csv
import hashlib
import subprocess
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

from .clean_dataset import IMAGE_EXTS, fingerprint, manifest_rows, split_dir
from .config import (CLASS_THRESHOLDS, CLEAN_DATASET_DIR, EXPECTED_NAMES, INFERENCE_IMGSZ,
                     IOU_THRESHOLD, KNOWN_FAILURES, PROJECT_ROOT, REPORTS_DIR, RUNS_DIR, YOLO_MODEL)
from .tune_v9 import labels, match, metrics

DEVICE = 0 if torch.cuda.is_available() else "cpu"


def predict(model, image):
    """使用正式辨識的尺寸與門檻，回傳（左, 上, 右, 下, 信心度, 類別編號）。"""
    result = model.predict(image, imgsz=INFERENCE_IMGSZ, iou=IOU_THRESHOLD,
                           conf=min(CLASS_THRESHOLDS.values()), device=DEVICE,
                           save=False, verbose=False)[0]
    limits = [CLASS_THRESHOLDS[name] for name in EXPECTED_NAMES]
    return [b for b in result.boxes.data.cpu().tolist() if b[4] >= limits[int(b[5])]]


def iou(a, b):
    """計算兩個像素座標框的 IoU。"""
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)


def seen_as(box, cls, predictions):
    """回傳這份食物被認成的類別與信心度。沒有框對上時回傳（None, 0）。"""
    hits = [p for p in predictions if iou(box, p) >= 0.5]
    if not hits:
        return None, 0.0
    # 有正確類別的框就算找到，否則取分數最高的錯誤類別。
    best = max(hits, key=lambda p: (int(p[5]) == cls, p[4]))
    return int(best[5]), best[4]


def check_known_failures(model, path=KNOWN_FAILURES):
    """逐一檢查已知錯誤，回傳每份食物現在被認成什麼。"""
    cases = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            cases[row["image"]].append(row)
    results = []
    for name, rows in cases.items():
        image = cv2.imread(str(PROJECT_ROOT / name))
        if image is None:
            raise ValueError(f"無法讀取圖片：{name}")
        predictions = predict(model, image)
        for row in rows:
            box = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
            cls, score = seen_as(box, EXPECTED_NAMES.index(row["label"]), predictions)
            found = "missed" if cls is None else EXPECTED_NAMES[cls]
            results.append(dict(image=name, food=row["food"], expected=row["label"],
                                predicted=found, conf=round(score, 3), correct=found == row["label"]))
    return results


def evaluate_split(model, root, split):
    """回傳各類別的成績，以及標註的食物實際被認成哪一類。"""
    folder = split_dir(root, split)
    files = sorted(p for p in (folder / "images").iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not files:
        raise ValueError(f"沒有圖片：{folder}")
    size = len(EXPECTED_NAMES)
    counts = np.zeros((size, 3), dtype=int)
    # 列是正確類別，欄是模型判斷的類別，最後一欄是完全沒找到。
    confusion = np.zeros((size, size + 1), dtype=int)
    for path in files:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"無法讀取圖片：{path}")
        truth = labels(folder / "labels" / f"{path.stem}.txt", image.shape)
        predictions = predict(model, image)
        counts[:, 2] += list(map(len, truth))
        for cls, _, correct in match(predictions, truth):
            counts[cls, int(not correct)] += 1
            counts[cls, 2] -= correct
        for cls, boxes in enumerate(truth):
            for box in boxes:
                found = seen_as(box, cls, predictions)[0]
                confusion[cls, size if found is None else found] += 1
    # mAP 需要所有信心度的結果，交給 Ultralytics 計算。
    with tempfile.TemporaryDirectory() as temp:
        config = Path(temp) / "data.yaml"
        images = (folder / "images").resolve().as_posix()
        config.write_text(yaml.safe_dump(dict(train=images, val=images, names=EXPECTED_NAMES)),
                          encoding="utf-8")
        box = model.val(data=str(config), imgsz=INFERENCE_IMGSZ, batch=16, device=DEVICE, workers=0,
                        plots=False, verbose=False, project=str(RUNS_DIR / "evaluation"),
                        name=f"record_{split}").box
    ap = {int(c): box.class_result(i)[2:] for i, c in enumerate(box.ap_class_index)}
    rows = []
    for i, name in enumerate(EXPECTED_NAMES):
        row = dict(label=name, images=len(files), objects=int(confusion[i].sum()), **metrics(counts[i]))
        del row["miss_rate"]
        # 沒有標註的類別無法評分，留空以免被當成 0 分。
        row["ap50"], row["ap50_95"] = ap.get(i, ("", ""))
        row |= {f"seen_as_{n}": int(v) for n, v in zip([*EXPECTED_NAMES, "missed"], confusion[i])}
        rows.append({k: round(float(v), 4) if isinstance(v, float) else v for k, v in row.items()})
    return rows


def git_commit():
    """回傳目前的提交編號，有未提交的程式修改時加上 -dirty。"""
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty", "--exclude=*"],
                              cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def append_rows(path, rows):
    """把結果接在 CSV 後面。欄位改變時停止，避免新舊資料錯位。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    exists = path.is_file()
    if exists:
        with path.open(encoding="utf-8", newline="") as stream:
            if next(csv.reader(stream)) != fields:
                raise ValueError(f"欄位與現有紀錄不同：{path}")
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def main():
    """評估指定權重並記錄結果。"""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=YOLO_MODEL)
    parser.add_argument("--split", choices=["train", "valid", "test"])
    parser.add_argument("--root", type=Path, default=CLEAN_DATASET_DIR)
    parser.add_argument("--reports", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    data = args.weights.read_bytes()
    if data.startswith(b"version https://git-lfs"):
        raise SystemExit("權重尚未下載，請先執行 git lfs pull")
    model = YOLO(str(args.weights))
    if list(model.names.values()) != EXPECTED_NAMES:
        raise ValueError(f"模型類別與設定不符：{model.names}")
    run = dict(time=datetime.now(timezone.utc).isoformat(timespec="seconds"), commit=git_commit(),
               weights=args.weights.name, weights_sha256=hashlib.sha256(data).hexdigest()[:12])

    known = check_known_failures(model)
    append_rows(args.reports / "known_failures.csv", [run | row for row in known])
    print(f"已知錯誤：答對 {sum(r['correct'] for r in known)} / {len(known)}")
    for row in known:
        print(f"  {row['image']} {row['food']}：應為 {row['expected']}，"
              f"模型判斷 {row['predicted']}（{row['conf']:.2f}）")
    if not args.split:
        return
    version = fingerprint(manifest_rows(args.root, (args.split,)))
    rows = evaluate_split(model, args.root, args.split)
    append_rows(args.reports / "class_metrics.csv",
                [run | dict(dataset=args.root.name, split=args.split, split_version=version) | r for r in rows])
    print(f"\n{args.root.name}/{args.split}，資料版本 {version}")
    for r in rows:
        print(f"{r['label']:12} P {r['precision']:.3f}  R {r['recall']:.3f}  F1 {r['f1']:.3f}  "
              f"AP50 {r['ap50']}  認成 " +
              " / ".join(f"{n} {r[f'seen_as_{n}']}" for n in [*EXPECTED_NAMES, "missed"]))


if __name__ == "__main__":
    main()
