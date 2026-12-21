"""從外部資料集挑出只標了蛋的圖片，另存成便當專案使用的格式。"""

from collections import Counter
import hashlib
import shutil
import yaml


# ================= 設定區 =================

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATASET_DIR, PROJECT_ROOT

SOURCE_DIR = PROJECT_ROOT / "egg_dataset"
OUTPUT_DIR = PROJECT_ROOT / "egg_dataset_filtered"

TARGET_CLASSES = {
    "hard boiled egg",
    "scramble eggs",
    "sunny side up",
}

# 來源資料的蛋可能有不同編號，匯入便當專案後一律用 3。
TARGET_ID = 3

SPLITS = ["train", "valid", "val", "test"]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}

# =========================================


def normalize_name(name):
    """統一類別名稱的寫法，方便比對不同來源的蛋類標籤。"""
    return " ".join(
        str(name).lower()
        .replace("_", " ")
        .replace("-", " ")
        .split()
    )


def image_hash(path):
    """依檔案內容產生識別碼，方便找出完全相同的圖片。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():

    """先找出來源資料中蛋的編號，再檢查標註、排除重複圖片並另存。"""
    yaml_path = SOURCE_DIR / "data.yaml"

    if not yaml_path.is_file():
        raise FileNotFoundError(
            f"找不到資料集 YAML：{yaml_path}"
        )

    with open(yaml_path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    names = data["names"]

    # 如果來源只列出名稱，就用排列順序當作編號，從 0 開始。
    if isinstance(names, list):
        names = dict(enumerate(names))
    else:
        names = {
            int(k): str(v)
            for k, v in names.items()
        }

    # 自動取得蛋類 ID
    egg_ids = {
        class_id
        for class_id, name in names.items()
        if normalize_name(name) in TARGET_CLASSES
    }

    if not egg_ids:
        raise ValueError("找不到指定的蛋類類別")

    print("\n找到的蛋類：")

    for class_id in sorted(egg_ids):
        print(f"{class_id}: {names[class_id]}")

    # 避免覆蓋之前篩選的資料
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"輸出資料夾已存在：{OUTPUT_DIR}"
        )

    # 統計原始資料集圖片雜湊值
    known_hashes = set()

    print("\n檢查原始資料集重複圖片...")

    for split in SPLITS:

        image_dir = DATASET_DIR / split / "images"

        if not image_dir.is_dir():
            continue

        for img in image_dir.iterdir():

            if img.suffix.lower() in IMAGE_EXTENSIONS:
                known_hashes.add(image_hash(img))

    out_images = OUTPUT_DIR / "images"
    out_labels = OUTPUT_DIR / "labels"

    out_images.mkdir(parents=True)
    out_labels.mkdir(parents=True)

    counts = Counter()
    skipped = Counter()
    total_images = 0

    # 讀取新資料集
    for split in SPLITS:

        image_dir = SOURCE_DIR / split / "images"
        label_dir = SOURCE_DIR / split / "labels"

        if not image_dir.is_dir():
            continue

        for image_path in sorted(image_dir.iterdir()):

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            label_path = (
                label_dir / f"{image_path.stem}.txt"
            )

            if not label_path.is_file():
                skipped["missing_label"] += 1
                continue

            lines = label_path.read_text(
                encoding="utf-8"
            ).splitlines()

            converted = []
            original_classes = []
            valid = True

            for line in lines:

                parts = line.split()

                if not parts:
                    continue

                # YOLO Detection 格式必須有五個欄位
                if len(parts) != 5:
                    valid = False
                    break

                try:
                    class_id = int(parts[0])
                    x, y, w, h = map(float, parts[1:])
                except ValueError:
                    valid = False
                    break

                if (
                    class_id not in names
                    or not 0 < w <= 1
                    or not 0 < h <= 1
                    or not 0 <= x <= 1
                    or not 0 <= y <= 1
                    or x - w / 2 < -0.001
                    or y - h / 2 < -0.001
                    or x + w / 2 > 1.001
                    or y + h / 2 > 1.001
                ):
                    valid = False
                    break

                # 暫時排除有其他類別標註的圖片
                if class_id not in egg_ids:
                    valid = False
                    break

                # 只換掉第一欄的類別編號，後面四欄的框位置和大小照原樣保留。
                converted.append(
                    f"{TARGET_ID} " + " ".join(parts[1:])
                )

                original_classes.append(class_id)

            if not valid or not converted:
                skipped["other_or_invalid_labels"] += 1
                continue

            digest = image_hash(image_path)

            if digest in known_hashes:
                skipped["duplicate"] += 1
                continue

            # 使用雜湊檔名避免檔名衝突
            new_name = f"egg_{digest}"

            new_image = (
                out_images /
                f"{new_name}{image_path.suffix.lower()}"
            )

            new_label = (
                out_labels / f"{new_name}.txt"
            )

            shutil.copy2(image_path, new_image)

            new_label.write_text(
                "\n".join(converted) + "\n",
                encoding="utf-8"
            )

            known_hashes.add(digest)

            total_images += 1
            counts.update(original_classes)

    print("\n" + "=" * 60)
    print("蛋類資料篩選完成")
    print("=" * 60)

    for class_id in sorted(egg_ids):
        print(
            f"{names[class_id]:20s} | "
            f"物件數：{counts[class_id]}"
        )

    print(f"\n圖片總數：{total_images}")
    print(f"蛋類標註總數：{sum(counts.values())}")
    print(f"排除統計：{dict(skipped)}")
    print(f"輸出位置：{OUTPUT_DIR}")

    print("\n請先人工確認圖片及標註，")
    print("不要直接將全部候選資料加入訓練集。")


if __name__ == "__main__":
    main()