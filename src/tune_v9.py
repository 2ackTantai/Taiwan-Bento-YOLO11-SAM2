"""用驗證集找合適的 V9 偵測參數。加上 --test 可在測試集比較新舊設定。"""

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
# 從 5% 到 90%，每隔 5 個百分點測一次信心度門檻。
SCORES = np.arange(5, 91, 5) / 100
# 保留原始設定當作比較基準，依序是圖片尺寸、去重門檻、各類信心度門檻。
BASELINE = (640, 0.45, [0.25] * 4)


def labels(path, shape):
    """把標註中的中心點和寬高比例換成原圖的左上、右下像素座標，按類別分組。"""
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
    """從最高分的預測框開始配對。類別相同且框的重疊比例 IoU 至少為 0.5 才算命中。"""
    remaining = [list(group) for group in truth]
    for x, y, r, b, score, cls in sorted(boxes, key=lambda row: -row[4]):
        group = remaining[int(cls)]
        best, index = 0, None
        for j, (gx, gy, gr, gb) in enumerate(group):
            inter = max(0, min(r, gr) - max(x, gx)) * max(0, min(b, gb) - max(y, gy))
            # 兩個框相交的面積除以合併面積。完全重合時是 1，完全分開時是 0。
            iou = inter / ((r-x)*(b-y) + (gr-gx)*(gb-gy) - inter)
            if iou > best:
                best, index = iou, j
        if best >= 0.5:
            # 這個標註已經配對成功，其他框再圈到它也不能重複得分。
            group.pop(index)
        yield int(cls), score, best >= 0.5


def measure(model, files, size, nms, thresholds):
    """跑完一組尺寸與去重門檻，回傳各信心度門檻的統計和平均每張耗時。"""
    # 依序按門檻和類別分組。最後三格記錄命中、誤判、漏判的數量。
    counts = np.zeros((len(thresholds), len(EXPECTED_NAMES), 3), dtype=int)
    device = 0 if torch.cuda.is_available() else "cpu"

    def predict(image):
        """辨識一張圖片，取回每個框的座標、信心度與類別編號。"""
        result = model.predict(image, imgsz=size, iou=nms, conf=float(thresholds.min()),
                               device=device, save=False, verbose=False)[0]
        return result.boxes.data.cpu().tolist()

    # 先試跑幾次，避免模型第一次啟動的時間拉高平均值。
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
        # 先假設所有標註都漏掉，每命中一個就從漏判數扣掉一個。
        counts[:, :, 2] += list(map(len, truth))
        for cls, score, correct in match(boxes, truth):
            # 同一個預測分數可以同時和多個門檻比較，省去重跑模型的時間。
            keep = score >= thresholds[:, cls]
            counts[:, cls, int(not correct)] += keep
            if correct:
                counts[:, cls, 2] -= keep
    return counts, elapsed * 1000 / len(files)


def metrics(count):
    """用正確偵測、誤判和漏判的數量，算出各項成績。"""
    # 例如實際有 5 顆蛋，找到 4 顆又多猜了 1 顆，則 tp=4、fp=1、fn=1。
    tp, fp, fn = map(int, count)
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
                f1=2*tp/max(1, 2*tp+fp+fn), miss_rate=fn/max(1, tp+fn))


def rows(size, iou, thresholds, counts, ms):
    """每類食物各產生一列，最後把所有類別的數量加總，計算整體成績。"""
    for name, threshold, count in zip(EXPECTED_NAMES + ["micro"],
                                      [*thresholds, "mixed" if len(set(thresholds)) > 1 else thresholds[0]],
                                      [*counts, counts.sum(axis=0)]):
        yield dict(imgsz=size, nms_iou=iou, label=name, conf=float(threshold) if threshold != "mixed"
                   else threshold, **metrics(count), ms_per_image=ms)


def save(name, data):
    """把比較結果寫入 CSV，第一列放欄位名稱。"""
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


def compare_test(model, files):
    """只用測試集比較兩組固定參數，避免用考題調整模型。"""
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
    """依指令選擇驗證或測試模式。只有驗證模式會搜尋參數並儲存結果。"""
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
            # 同一種尺寸和去重設定下，每類食物各自挑 F1 最高的信心度門檻。
            best = [max(range(len(SCORES)), key=lambda i: metrics(counts[i, c])["f1"])
                    for c in range(len(EXPECTED_NAMES))]
            selected = counts[best, range(len(best))]
            # 四類各占四分之一，避免數量較多的蔬菜主導結果。
            macro = np.mean([metrics(count)["f1"] for count in selected])
            candidate = (float(macro), size, nms, SCORES[best].tolist())
            candidates.append(candidate)
            print(candidate, round(ms, 2), "ms/image", flush=True)

    macro, size, nms, scores = max(candidates, key=lambda c: c[0])
    # 把原始設定和選出的設定各跑一次，比較實際耗時與辨識成績。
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
