"""把網路下載的 YOLO 資料集轉成四個類別，加入補充資料集。

約八成放進訓練，兩成只用來評分。同一張原圖的不同版本會留在同一組，
已經出現在 bento_clean 的照片會略過。
"""

import argparse
import csv
import hashlib
import shutil
from collections import Counter
from pathlib import Path

import yaml

from .clean_dataset import (IMAGE_EXTS, Sample, dedupe_boxes, group_samples, load_dataset, print_counts,
                            source_name)
from .config import CLEAN_DATASET_DIR, EXPECTED_NAMES, IMPORT_CLASSES, PROJECT_ROOT, SUPPLEMENT_DIR
from .merge import convert_label, load_names

EXCLUDE = -1
# 每五組照片保留一組評分。
TEST_ONE_IN = 5


def normalize(name):
    """統一類別名稱的寫法，方便比對不同來源。"""
    return " ".join(str(name).lower().replace("_", " ").replace("-", " ").split())


def load_mapping(path):
    """讀取對應表，回傳「類別名稱 → 新編號」。None 代表忽略這個框。"""
    groups = yaml.safe_load(path.read_text(encoding="utf-8"))
    targets = {**{name: i for i, name in enumerate(EXPECTED_NAMES)}, "ignore": None, "exclude_image": EXCLUDE}
    mapping = {}
    for group, names in groups.items():
        for name in map(normalize, names):
            if name in mapping:
                raise ValueError(f"類別重複設定：{name}")
            mapping[name] = targets[group]
    return mapping


def read_export(folder, mapping, focus):
    """讀取一份 Roboflow 匯出的資料，回傳含有 focus 類別的照片與略過統計。"""
    names = load_names(folder / "data.yaml")
    unknown = sorted(n for n in names.values() if normalize(n) not in mapping)
    if unknown:
        raise ValueError(f"{folder.name} 有尚未設定的類別，請補進 {IMPORT_CLASSES.name}：{unknown}")
    focus_ids = {i for i, n in names.items() if normalize(n) in focus} if focus else set(names)
    samples, skipped = [], Counter()
    for split in ("train", "valid", "val", "test"):
        images = folder / split / "images"
        if not images.is_dir():
            continue
        for image in sorted(p for p in images.iterdir() if p.suffix.lower() in IMAGE_EXTS):
            label = folder / split / "labels" / f"{image.stem}.txt"
            lines = [line for line in label.read_text(encoding="utf-8-sig").splitlines()
                     if line.strip()] if label.is_file() else []
            ids = {int(line.split()[0]) for line in lines}
            if not ids & focus_ids:
                skipped["沒有指定的食物"] += 1
                continue
            targets = {i: mapping[normalize(names[i])] for i in ids}
            if EXCLUDE in targets.values():
                skipped["含有無法歸類的食物"] += 1
                continue
            remap = {i: t for i, t in targets.items() if t is not None}
            lines = [line for line in lines if int(line.split()[0]) in remap]
            converted = [convert_label(line, remap) for line in lines]
            # 漏掉任何一個框，都會讓模型把那份食物當成背景，所以整張不用。
            if not converted or None in converted:
                skipped["標註格式錯誤或沒有可用的框"] += 1
                continue
            boxes = [(int(c), *map(float, box)) for c, *box in map(str.split, converted)]
            samples.append(Sample("import", image, dedupe_boxes(boxes)[0]))
    return samples, skipped


def assign_splits(imported, existing):
    """去掉和現有資料重複的照片，再以原圖名稱固定分組，重跑結果不變。"""
    seen = set(map(id, existing))
    kept, duplicates = [], 0
    for group in group_samples(existing + imported):
        fresh = [s for s in group if id(s) not in seen]
        if len(fresh) != len(group):
            duplicates += len(fresh)
            continue
        key = min(source_name(s.image.stem) for s in fresh)
        test = int(hashlib.sha256(key.encode()).hexdigest(), 16) % TEST_ONE_IN == 0
        # 評分時每張原圖只算一次，避免資料增強的版本重複計分。
        for sample in sorted(fresh, key=lambda s: s.image.name)[:1 if test else None]:
            sample.split = "test" if test else "train"
            kept.append(sample)
    return kept, duplicates


def main():
    """轉換下載的資料夾並寫入補充資料集。"""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+", help="解壓縮後含有 data.yaml 的資料夾")
    parser.add_argument("--focus", nargs="*", default=["braised egg", "boiled egg", "black rice",
                                                      "black glutinous rice", "brown rice", "purple rice"],
                        help="只匯入含有這些食物的照片，不加名稱代表全部匯入")
    parser.add_argument("--clean-root", type=Path, default=CLEAN_DATASET_DIR)
    parser.add_argument("--output", type=Path, default=SUPPLEMENT_DIR)
    parser.add_argument("--dry-run", action="store_true", help="只列出統計，不寫入檔案")
    args = parser.parse_args()
    mapping = load_mapping(IMPORT_CLASSES)
    focus = set(map(normalize, args.focus))
    imported, sources = [], {}
    for folder in args.folders:
        samples, skipped = read_export(folder, mapping, focus)
        print(f"{folder.name}：可用 {len(samples)} 張，略過 {dict(skipped)}")
        imported += samples
        sources.update((id(s), folder.name) for s in samples)
    existing = load_dataset(args.clean_root)
    # 範例圖和先前的補充照片也要避開，才能維持評分公平。
    existing += [Sample("test", p) for folder in (PROJECT_ROOT / "img", PROJECT_ROOT / "img_test",
                                                         *args.output.glob("*/images"))
                 for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
    kept, duplicates = assign_splits(imported, existing)
    print(f"與現有資料重複而略過：{duplicates}")
    print_counts(kept)
    if args.dry_run or not kept:
        return
    rows = []
    for sample in kept:
        digest = hashlib.sha256(sample.image.read_bytes()).hexdigest()
        stem = f"web_{digest}"
        folder = args.output / sample.split
        for kind in ("images", "labels"):
            (folder / kind).mkdir(parents=True, exist_ok=True)
        shutil.copy2(sample.image, folder / "images" / f"{stem}{sample.image.suffix.lower()}")
        (folder / "labels" / f"{stem}.txt").write_text(
            "".join(f"{c} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n" for c, x, y, w, h in sample.boxes),
            encoding="ascii", newline="\n")
        rows.append([sample.split, stem, sources[id(sample)], sample.image.name])
    # 保留每張照片的來源，日後標示作者或移除特定來源時會用到。
    log = args.output / "sources.csv"
    fresh = not log.is_file()
    with log.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        if fresh:
            writer.writerow(["split", "image", "source", "original"])
        writer.writerows(rows)
    print(f"輸出位置：{args.output}")


if __name__ == "__main__":
    main()
