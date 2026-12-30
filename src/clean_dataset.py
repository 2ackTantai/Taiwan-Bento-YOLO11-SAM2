"""從 datasets/bento 產生 datasets/bento_clean，並用清單檔確認每次得到的資料相同。

build     套用固定規則與人工修正表，產生清理版資料集
audit     只檢查現有資料集，不改動任何檔案
manifest  把現有資料集的檔案雜湊寫成清單，供提交到 Git
verify    比對現有資料集與清單是否一致
"""

import argparse
import csv
import hashlib
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import (CLEAN_DATASET_DIR, CLEAN_MANIFEST, CLEAN_OVERRIDES, DATASET_DIR,
                     EXPECTED_NAMES, PROJECT_ROOT)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
# 同一張原圖跨分組時，保留最前面分組的版本。先保住測試集，成績才有意義。
SPLIT_PRIORITY = ("test", "valid", "train")
# 兩個框的 IoU 超過這個值，就視為重複標註同一份食物。
DUPLICATE_BOX_IOU = 0.9
# 感知雜湊共 256 位元，相差不超過這個數量就視為同一張照片。
HASH_BITS = 10
MANIFEST_FIELDS = ["split", "image", "image_sha256", "label_sha256", *EXPECTED_NAMES]


@dataclass
class Sample:
    """一張圖片和它的標註。boxes 每筆是（類別編號, x, y, w, h），座標為 0 到 1。"""

    split: str
    image: Path
    boxes: list = field(default_factory=list)


def split_dir(root, split):
    """回傳分組資料夾。驗證集可以叫 valid 或 val。"""
    path = root / split
    return root / "val" if split == "valid" and not path.is_dir() else path


def read_boxes(path):
    """讀取 YOLO 標註，遇到格式錯誤就停下來並指出是哪一行。"""
    boxes = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cls, *box = line.split()
            cls, box = int(cls), tuple(map(float, box))
            x, y, w, h = box
        except ValueError:
            raise ValueError(f"標註格式錯誤：{path} 第 {number} 行") from None
        if (cls not in range(len(EXPECTED_NAMES)) or not (0 < w <= 1 and 0 < h <= 1)
                or min(x - w/2, y - h/2) < -1e-4 or max(x + w/2, y + h/2) > 1 + 1e-4):
            raise ValueError(f"標註超出範圍：{path} 第 {number} 行")
        boxes.append((cls, *box))
    return boxes


def load_folder(folder, split):
    """讀取一個含有 images 和 labels 的資料夾，兩邊必須一一對應。"""
    images = sorted(p for p in (folder / "images").iterdir() if p.suffix.lower() in IMAGE_EXTS)
    stems = [p.stem for p in images]
    labels = {p.stem for p in (folder / "labels").glob("*.txt")}
    if len(set(stems)) != len(stems):
        raise ValueError(f"圖片主檔名重複：{folder}")
    if set(stems) != labels:
        raise ValueError(f"圖片與標註沒有一一對應：{folder}，例如 {sorted(set(stems) ^ labels)[:5]}")
    return [Sample(split, p, read_boxes(folder / "labels" / f"{p.stem}.txt")) for p in images]


def load_dataset(root, splits=SPLIT_PRIORITY):
    """讀取資料集的指定分組，預設三組都讀。"""
    return [s for split in splits for s in load_folder(split_dir(root, split), split)]


def source_name(stem):
    """去掉 merge.py 和 Roboflow 加上的雜湊，找回原始照片的名稱。"""
    return re.sub(r"\.rf\.[0-9a-zA-Z]+", "", re.sub(r"_[0-9a-f]{12}$", "", stem))


def perceptual_hash(path):
    """比較相鄰像素的明暗，算出 256 位元雜湊。重新壓縮或縮放後幾乎不變。"""
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"無法讀取圖片：{path}")
    small = cv2.resize(image, (17, 16), interpolation=cv2.INTER_AREA)
    return np.packbits(small[:, 1:] > small[:, :-1])


def group_samples(samples):
    """把同一張原圖的不同版本歸為一組。水平翻轉或重新裁切的照片只能靠檔名辨認。"""
    parent = list(range(len(samples)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, sample in enumerate(samples):
        parent[find(i)] = find(first.setdefault(source_name(sample.image.stem), i))
    if samples:
        hashes = np.stack([perceptual_hash(s.image) for s in samples])
        for i in range(len(samples) - 1):
            distance = np.bitwise_count(hashes[i + 1:] ^ hashes[i]).sum(axis=1)
            for j in np.flatnonzero(distance <= HASH_BITS):
                parent[find(i + 1 + int(j))] = find(i)
    groups = defaultdict(list)
    for i, sample in enumerate(samples):
        groups[find(i)].append(sample)
    return list(groups.values())


def drop_leaks(samples):
    """同一張原圖只留在一個分組，回傳（保留的圖片, 移除的圖片）。"""
    kept, dropped = [], []
    for group in group_samples(samples):
        owner = min((s.split for s in group), key=SPLIT_PRIORITY.index)
        for sample in group:
            (kept if sample.split == owner else dropped).append(sample)
    return kept, dropped


def box_iou(a, b):
    """計算兩個標註框的 IoU。"""
    (_, ax, ay, aw, ah), (_, bx, by, bw, bh) = a, b
    iw = min(ax + aw/2, bx + bw/2) - max(ax - aw/2, bx - bw/2)
    ih = min(ay + ah/2, by + bh/2) - max(ay - ah/2, by - bh/2)
    inter = max(0, iw) * max(0, ih)
    return inter / (aw*ah + bw*bh - inter)


def dedupe_boxes(boxes):
    """刪除同類別的重複框。同一位置標成不同類別時無法判斷對錯，只回報不刪除。"""
    kept, conflicts = [], []
    for box in boxes:
        overlaps = [old for old in kept if box_iou(old, box) >= DUPLICATE_BOX_IOU]
        if any(old[0] == box[0] for old in overlaps):
            continue
        conflicts += [(old[0], box[0]) for old in overlaps]
        kept.append(box)
    return kept, conflicts


def apply_overrides(samples, path):
    """套用人工修正表。欄位是 image、action、box、from、to，box 從 1 開始數。

    exclude 移除整張圖，delete 刪除一個框，relabel 改掉一個框的類別。
    from 必須符合目前的類別，避免來源資料變動後改錯框。
    """
    if not path.is_file():
        return samples
    by_stem = {s.image.stem: s for s in samples}
    excluded, deleted = set(), defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for number, row in enumerate(csv.DictReader(stream), 2):
            where = f"{path.name} 第 {number} 行"
            stem, action = row["image"], row["action"]
            if stem not in by_stem:
                raise ValueError(f"{where}：找不到圖片 {stem}")
            if action == "exclude":
                excluded.add(stem)
                continue
            if action not in ("delete", "relabel"):
                raise ValueError(f"{where}：不支援的動作 {action}")
            boxes, index = by_stem[stem].boxes, int(row["box"]) - 1
            if index not in range(len(boxes)) or EXPECTED_NAMES[boxes[index][0]] != row["from"]:
                raise ValueError(f"{where}：第 {row['box']} 個框不是 {row['from']}")
            if action == "delete":
                deleted[stem].add(index)
            else:
                boxes[index] = (EXPECTED_NAMES.index(row["to"]), *boxes[index][1:])
    for stem, indexes in deleted.items():
        sample = by_stem[stem]
        sample.boxes = [b for i, b in enumerate(sample.boxes) if i not in indexes]
    return [s for s in samples if s.image.stem not in excluded]


def manifest_rows(root, splits=SPLIT_PRIORITY):
    """列出每張圖片與標註的雜湊。標註以內容計算，不受 Windows 換行影響。"""
    rows = []
    for sample in load_dataset(root, splits):
        label = sample.image.parent.parent / "labels" / f"{sample.image.stem}.txt"
        text = label.read_text(encoding="utf-8-sig").strip()
        counts = Counter(box[0] for box in sample.boxes)
        rows.append(dict(zip(MANIFEST_FIELDS, [
            sample.split, sample.image.name,
            hashlib.sha256(sample.image.read_bytes()).hexdigest(),
            hashlib.sha256(text.encode()).hexdigest(),
            *(str(counts[i]) for i in range(len(EXPECTED_NAMES)))])))
    return sorted(rows, key=lambda r: (r["split"], r["image"]))


def fingerprint(rows):
    """把整份清單濃縮成 12 個字元，記錄成績時用來辨認資料版本。"""
    text = "\n".join(",".join(row[k] for k in MANIFEST_FIELDS) for row in rows)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def write_manifest(root, path):
    """寫出清單檔並印出資料版本。"""
    rows = manifest_rows(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"清單：{path}，{len(rows)} 張圖片，資料版本 {fingerprint(rows)}")


def verify(root, path):
    """找出和清單不同的檔案，完全一致時回傳 True。"""
    with path.open(encoding="utf-8", newline="") as stream:
        expected = {(r["split"], r["image"]): r for r in csv.DictReader(stream)}
    actual = {(r["split"], r["image"]): r for r in manifest_rows(root)}
    problems = [("缺少", k) for k in expected.keys() - actual.keys()]
    problems += [("多出", k) for k in actual.keys() - expected.keys()]
    problems += [("內容不同", k) for k in expected.keys() & actual.keys() if expected[k] != actual[k]]
    for problem, key in sorted(problems)[:20]:
        print(f"{problem}：{'/'.join(key)}")
    print(f"共 {len(problems)} 個差異" if problems else f"與清單一致，資料版本 {fingerprint(list(actual.values()))}")
    return not problems


def print_counts(samples):
    """列出各分組的圖片數與各類別的框數。"""
    print(f"{'split':8}{'images':>8}" + "".join(f"{name:>13}" for name in EXPECTED_NAMES))
    for split in reversed(SPLIT_PRIORITY):
        part = [s for s in samples if s.split == split]
        counts = Counter(box[0] for s in part for box in s.boxes)
        print(f"{split:8}{len(part):8}" + "".join(f"{counts[i]:13}" for i in range(len(EXPECTED_NAMES))))


def report_problems(samples):
    """列出跨分組的重複照片、類別衝突的框，以及混進訓練集的範例圖。"""
    _, leaked = drop_leaks(samples)
    print(f"\n與其他分組重複的圖片：{len(leaked)}")
    for sample in leaked[:20]:
        print(f"  {sample.split}/{sample.image.name}")
    conflicts = [(s, pair) for s in samples for pair in dedupe_boxes(s.boxes)[1]]
    print(f"同一位置標成不同類別：{len(conflicts)}（請人工確認後寫進修正表）")
    for sample, (a, b) in conflicts[:20]:
        print(f"  {sample.split}/{sample.image.name}：{EXPECTED_NAMES[a]} / {EXPECTED_NAMES[b]}")
    # img/ 和 img_test/ 的照片用來檢查已知錯誤，進了訓練集就不能證明模型學會了。
    examples = [Sample("test", p) for folder in ("img", "img_test")
                for p in sorted((PROJECT_ROOT / folder).iterdir())
                if p.suffix.lower() in IMAGE_EXTS]
    train = [s for s in samples if s.split == "train"]
    for group in group_samples(examples + train):
        names = [s.image.name for s in group if s in examples]
        copies = [s.image.name for s in group if s not in examples]
        if names and copies:
            print(f"警告：範例圖 {names[0]} 出現在訓練集：{copies[0]}")


def build(source, output, extras, overrides, extra_sets=()):
    """讀取合併後的資料、套用修正、排除跨分組重複，再寫出清理版。"""
    if output.exists():
        raise FileExistsError(f"輸出資料夾已存在，請先改名或移走：{output}")
    samples = load_dataset(source)
    for extra in extras:
        # 額外照片只加入訓練集，驗證與測試的題目維持不變。
        samples += load_folder(extra, "train")
    for extra in extra_sets:
        # 已分好組的補充照片保留原本的分組，讓驗證與測試也涵蓋新的食物。
        samples += [s for split in SPLIT_PRIORITY if split_dir(extra, split).is_dir()
                    for s in load_folder(split_dir(extra, split), split)]
    if len({(s.split, s.image.stem) for s in samples}) != len(samples):
        raise ValueError("額外照片與原資料集的檔名重複")
    print("清理前")
    print_counts(samples)
    samples = apply_overrides(samples, overrides)
    report_problems(samples)
    for sample in samples:
        sample.boxes = dedupe_boxes(sample.boxes)[0]
    samples, _ = drop_leaks(samples)
    # 先寫到暫存資料夾，全部成功才改成正式名稱，避免留下不完整的資料集。
    partial = output.with_name(output.name + "_partial")
    if partial.exists():
        raise FileExistsError(f"上次中斷留下的資料夾，請確認後移除：{partial}")
    for split in SPLIT_PRIORITY:
        for kind in ("images", "labels"):
            (partial / split / kind).mkdir(parents=True)
    for s in samples:
        shutil.copy2(s.image, partial / s.split / "images" / s.image.name)
        (partial / s.split / "labels" / f"{s.image.stem}.txt").write_text(
            "".join(f"{c} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n" for c, x, y, w, h in s.boxes),
            encoding="ascii", newline="\n")
    partial.rename(output)
    print("\n清理後")
    print_counts(samples)
    print(f"輸出位置：{output}")


def main():
    """依子指令建立、檢查或比對清理版資料集。"""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "audit", "manifest", "verify"])
    parser.add_argument("--source", type=Path, default=DATASET_DIR, help="build 的來源資料集")
    parser.add_argument("--root", type=Path, default=CLEAN_DATASET_DIR, help="清理版資料集")
    parser.add_argument("--extra-train", type=Path, nargs="*", default=[],
                        help="只加入訓練集的資料夾，例如 egg_dataset_filtered")
    parser.add_argument("--extra", type=Path, nargs="*", default=[],
                        help="已分成 train、valid、test 的補充資料集")
    parser.add_argument("--overrides", type=Path, default=CLEAN_OVERRIDES)
    parser.add_argument("--manifest", type=Path, default=CLEAN_MANIFEST)
    args = parser.parse_args()
    if args.command == "build":
        build(args.source, args.root, args.extra_train, args.overrides, args.extra)
    elif args.command == "audit":
        samples = load_dataset(args.root)
        print_counts(samples)
        report_problems(samples)
    elif args.command == "manifest":
        write_manifest(args.root, args.manifest)
    elif not verify(args.root, args.manifest):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
