"""把兩份資料集整理成同一套食物類別，保留原本的訓練、驗證和測試分組。"""

import shutil
import hashlib
from collections import Counter
import yaml

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATASET_DIR, EXPECTED_NAMES as TARGET_CLASSES, PROJECT_ROOT as BASE_DIR

target_to_id = {
    name: i for i, name in enumerate(TARGET_CLASSES)
}

# ================= 類別對應 =================

MAPPINGS = {
    "taiwan_bento": {
        "Egg Category": "egg",
        "Fried Food": "meat",
        "Rice": "rice_staple",
        "Soy products": None,
        "Starchy Foods Noodles": "rice_staple",
        "Tofu products": None,
        "eggplant": "vegetable",
        "fried_stinky_tofu": None,
        "meat": "meat",
        "mushrooms": "vegetable",
        "seafood": "meat",
        "sweet_sour_chicken": "meat",
        "vegetable category": "vegetable",
    },

    "old_merged": {
        "rice_staple": "rice_staple",
        "meat": "meat",
        "vegetable": "vegetable",
        "egg": "egg",
        "soy_tofu": None,
        "seafood": "meat",
    },
}

# ================= 資料集路徑 =================

DATASETS = [
    {
        "key": "old_merged",
        "dir": BASE_DIR / "merged_bento_foodseg",
        "prefix": "old_",
    },
    {
        "key": "taiwan_bento",
        "dir": BASE_DIR / "bento_data",
        "prefix": "new_bento_",
    },
]

OUTPUT_DIR = DATASET_DIR

SPLITS = ["train", "valid", "test"]

IMG_EXTS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}

# ================= 讀取 YAML =================

def load_names(yaml_path):
    """讀取各類別的編號與名稱，統一整理成「編號 → 名稱」。"""
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    names = cfg.get("names", [])

    if isinstance(names, dict):
        return {
            int(k): str(v)
            for k, v in names.items()
        }

    return {
        i: str(v)
        for i, v in enumerate(names)
    }


# ================= 圖片重複檢查 =================

def image_hash(img_path):
    """用檔案內容判斷兩張圖片是否完全一樣，即使檔名不同也能比對。"""
    return hashlib.sha256(
        img_path.read_bytes()
    ).hexdigest()


# ================= 標註格式轉換 =================

def convert_label(line, id_remap):
    """把一行標註換成新的類別編號和方框座標，無法使用時回傳 None。"""
    parts = line.strip().split()

    if len(parts) < 5:
        return None

    try:
        old_id = int(parts[0])
        coords = [float(v) for v in parts[1:]]
    except ValueError:
        return None

    if old_id not in id_remap:
        return None

    if not all(0 <= v <= 1 for v in coords):
        return None

    new_id = id_remap[old_id]

    # YOLO Detection 格式
    # class x_center y_center width height
    if len(coords) == 4:
        x, y, w, h = coords

    # 把多邊形換成剛好能包住它的矩形框。
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        # 多邊形的座標依序是 x、y、x、y。分開取出後，就能找出最外面的四條邊。
        xs = coords[0::2]
        ys = coords[1::2]

        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)

        # YOLO 要求的是框的中心點和寬高，所以用左右邊界的平均值算中心。
        x = (xmin + xmax) / 2
        y = (ymin + ymax) / 2
        w = xmax - xmin
        h = ymax - ymin

    else:
        return None

    if w <= 0 or h <= 0:
        return None

    if (
        x - w / 2 < -0.00001
        or y - h / 2 < -0.00001
        or x + w / 2 > 1.00001
        or y + h / 2 > 1.00001
    ):
        return None

    return (
        f"{new_id} {x:.8f} {y:.8f} "
        f"{w:.8f} {h:.8f}"
    )


# ================= 合併資料集 =================

def merge():

    # 避免覆蓋之前合併的結果
    """檢查來源、轉換標註、略過重複圖片，最後寫出合併後的資料集。"""
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"輸出資料夾已存在：{OUTPUT_DIR}\n"
            "請先重新命名或移走舊的輸出資料夾。"
        )

    # 確認來源資料集存在
    for ds in DATASETS:
        yaml_file = ds["dir"] / "data.yaml"

        if not yaml_file.exists():
            raise FileNotFoundError(
                f"找不到：{yaml_file}"
            )

        for split in SPLITS:
            for folder in ["images", "labels"]:
                path = ds["dir"] / split / folder

                if not path.is_dir():
                    raise FileNotFoundError(
                        f"找不到資料夾：{path}"
                    )

    # 建立輸出資料夾
    for split in SPLITS:
        (OUTPUT_DIR / split / "images").mkdir(
            parents=True, exist_ok=True
        )
        (OUTPUT_DIR / split / "labels").mkdir(
            parents=True, exist_ok=True
        )

    stats = Counter()
    split_stats = Counter()
    dataset_stats = Counter()
    seen_hashes = set()

    skipped_duplicate = 0
    skipped_empty = 0
    skipped_invalid_labels = 0

    for ds in DATASETS:

        ds_dir = ds["dir"]
        yaml_file = ds_dir / "data.yaml"

        src_id_to_name = load_names(yaml_file)
        name_map = MAPPINGS[ds["key"]]

        print(f"\n處理資料集：{ds_dir.name}")

        # 建立舊 ID → 新 ID 的對應
        id_remap = {}

        for old_id, raw_name in src_id_to_name.items():

            target_cls = name_map.get(raw_name)
            # 明確設為 None 的豆製品不匯入，未知類別仍須報錯。
            if raw_name in name_map and target_cls is None:
                continue

            if target_cls in target_to_id:
                new_id = target_to_id[target_cls]
                id_remap[old_id] = new_id

                print(
                    f"  {old_id}: {raw_name}"
                    f" -> {new_id}: {target_cls}"
                )
            else:
                raise ValueError(
                    f"尚未設定類別對應：{raw_name}"
                )

        for split in SPLITS:

            img_dir = ds_dir / split / "images"
            lbl_dir = ds_dir / split / "labels"

            for img_path in sorted(img_dir.iterdir()):

                if not img_path.is_file():
                    continue

                if img_path.suffix.lower() not in IMG_EXTS:
                    continue

                lbl_path = lbl_dir / (
                    img_path.stem + ".txt"
                )

                converted_lines = []

                # 讀取並轉換標註
                if lbl_path.exists():
                    with open(
                        lbl_path, "r", encoding="utf-8"
                    ) as lf:

                        for line in lf:

                            if not line.strip():
                                continue

                            converted = convert_label(
                                line, id_remap
                            )

                            if converted is not None:
                                converted_lines.append(
                                    converted
                                )
                            else:
                                skipped_invalid_labels += 1

                # 沒有有效標註則略過
                if not converted_lines:
                    skipped_empty += 1
                    continue

                # 檢查完全相同的圖片
                img_hash = image_hash(img_path)

                # 所有分組共用同一份記錄，已收過的圖片就不再加入。
                if img_hash in seen_hashes:
                    skipped_duplicate += 1
                    continue

                seen_hashes.add(img_hash)

                # 建立新檔名
                new_stem = (
                    f"{ds['prefix']}"
                    f"{img_path.stem}_"
                    f"{img_hash[:12]}"
                )

                dst_img = (
                    OUTPUT_DIR / split / "images"
                    / f"{new_stem}{img_path.suffix.lower()}"
                )

                dst_lbl = (
                    OUTPUT_DIR / split / "labels"
                    / f"{new_stem}.txt"
                )

                # 複製圖片
                shutil.copy2(img_path, dst_img)

                # 儲存轉換後的標註
                with open(
                    dst_lbl, "w", encoding="utf-8"
                ) as f:
                    f.write(
                        "\n".join(converted_lines) + "\n"
                    )

                # 統計資料
                split_stats[split] += 1
                dataset_stats[ds["key"]] += 1

                for line in converted_lines:
                    cls_id = int(line.split()[0])
                    stats[TARGET_CLASSES[cls_id]] += 1

    # ================= 建立新 YAML =================

    out_yaml = {
        "path": str(OUTPUT_DIR.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(TARGET_CLASSES),
        "names": TARGET_CLASSES,
    }

    with open(
        OUTPUT_DIR / "data.yaml",
        "w",
        encoding="utf-8"
    ) as f:
        yaml.safe_dump(
            out_yaml,
            f,
            sort_keys=False,
            allow_unicode=True,
        )

    # ================= 印出合併結果 =================

    print("\n" + "=" * 50)
    print("資料集合併完成！")
    print("=" * 50)

    print("\n各資料集保留圖片數量：")
    for ds in DATASETS:
        key = ds["key"]
        print(f"  {key}: {dataset_stats[key]}")

    print("\n各資料夾圖片數量：")
    for split in SPLITS:
        print(f"  {split}: {split_stats[split]}")

    print(f"\n總圖片數：{sum(split_stats.values())}")
    print(f"略過重複圖片：{skipped_duplicate}")
    print(f"略過無有效標註圖片：{skipped_empty}")
    print(f"略過無效標註：{skipped_invalid_labels}")

    print("\n各類別標註框數量：")
    for cls in TARGET_CLASSES:
        print(f"  {cls}: {stats[cls]}")

    print(f"\n輸出位置：{OUTPUT_DIR}")
    print(f"YAML：{OUTPUT_DIR / 'data.yaml'}")


if __name__ == "__main__":
    merge()
