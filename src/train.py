"""用已標註的便當圖片訓練 YOLO，完成後評估表現最好的模型。"""

import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CLEAN_DATASET_DIR, EXPECTED_NAMES, IMGSZ, RUNS_DIR, SUPPLEMENT_DIR, TRAIN_MODEL
from src.dataset import prepare_data_yaml


# ================= 設定區（清理版四類食物） =================

MODEL_WEIGHTS = str(TRAIN_MODEL)
# 一輪代表走過一次訓練資料。連續 PATIENCE 輪沒有進步就提早結束。
EPOCHS = 100
PATIENCE = 25
# 學習率決定每次調整模型的幅度。LR0 是起始值，LRF 是結束時的倍率。
LR0 = 0.001
LRF = 0.01
CLOSE_MOSAIC = 10
# 每批同時處理的圖片數量，顯示卡記憶體不足時可以調小。
BATCH_SIZE = 16

# 優化器設定
OPTIMIZER = "AdamW"
WEIGHT_DECAY = 0.0005
WARMUP_EPOCHS = 3.0
WARMUP_BIAS_LR = 0.0
COS_LR = True

# 資料增強設定
# 模擬不同的顏色濃淡和光線，讓模型看過更多拍攝情況。
HSV_H = 0.01
HSV_S = 0.3
HSV_V = 0.2
DEGREES = 5.0
TRANSLATE = 0.1
# 清理版已包含重新裁切的橫向與直向照片，降低額外縮放及拼圖比例。
SCALE = 0.2
MULTI_SCALE = 0.15
FLIPLR = 0.5
FLIPUD = 0.0
# 隨機把多張照片拼成一張來訓練。0.25 代表使用機率為 25%。
MOSAIC = 0.25
MIXUP = 0.0

# 系統設定
WORKERS = 2
CACHE = False
AMP = True
SEED = 42
SAVE_PERIOD = 10

# 輸出位置
PROJECT_DIR = str(RUNS_DIR / "bento_foodseg")
RUN_NAME = f"yolo11n_v9_clean_from_coco_{IMGSZ}"

# 訓練完成後進行最終測試
RUN_TEST_VAL = True


# 四種類別設定，meat 包含海鮮。
def check_training_dataset(dataset_dir: Path, *, supplemental=False) -> None:
    """檢查圖片與標註是否配對，統計各類數量，並找出格式錯誤。"""

    image_dir = dataset_dir / "train" / "images"
    label_dir = dataset_dir / "train" / "labels"

    if not image_dir.is_dir():
        raise FileNotFoundError(f"找不到圖片資料夾：{image_dir}")

    if not label_dir.is_dir():
        raise FileNotFoundError(f"找不到標註資料夾：{label_dir}")

    image_extensions = {
        ".jpg", ".jpeg", ".png", ".bmp", ".webp",
        ".tif", ".tiff"
    }

    images = [
        p for p in image_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in image_extensions
    ]

    if not images:
        raise ValueError("訓練資料夾內沒有圖片")

    class_counts = {
        i: 0 for i in range(len(EXPECTED_NAMES))
    }

    missing_labels = []
    invalid_labels = []
    image_stems = set()

    egg_images = 0

    for image_path in images:

        if image_path.stem in image_stems:
            raise ValueError(
                f"發現相同圖片主檔名：{image_path.stem}"
            )

        image_stems.add(image_path.stem)

        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.is_file():
            missing_labels.append(image_path.name)
            continue

        has_egg = False

        lines = label_path.read_text(
            encoding="utf-8-sig"
        ).splitlines()

        for line_number, line in enumerate(lines, start=1):

            parts = line.split()

            # 空白行直接略過。空餐盒可以有一個沒有任何框的標註檔。
            if not parts:
                continue

            # YOLO Detection 格式：class x y w h
            if len(parts) != 5:

                invalid_labels.append(
                    f"{label_path.name} 第 {line_number} 行"
                )
                continue

            try:
                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:])

            except ValueError:

                invalid_labels.append(
                    f"{label_path.name} 第 {line_number} 行"
                )
                continue

            if (
                class_id not in class_counts
                or not 0 <= x <= 1
                or not 0 <= y <= 1
                or not 0 < w <= 1
                or not 0 < h <= 1
                or (supplemental and min(x-w/2, y-h/2, 1-x-w/2, 1-y-h/2) < -1e-6)
            ):

                invalid_labels.append(
                    f"{label_path.name} 第 {line_number} 行"
                )
                continue

            class_counts[class_id] += 1

            if class_id == 3:
                has_egg = True

        if has_egg:
            egg_images += 1

    orphan_labels = [
        p.name
        for p in label_dir.glob("*.txt")
        if p.stem not in image_stems
    ]

    total_objects = sum(class_counts.values())

    print("\n" + "=" * 75)
    print("清理版訓練資料集檢查")
    print("=" * 75)

    print(f"訓練圖片總數：{len(images)}")
    print(f"訓練物件總數：{total_objects}")
    print(f"包含蛋類的圖片：{egg_images}")
    print(f"缺少標註的圖片：{len(missing_labels)}")
    print(f"錯誤標註數量：{len(invalid_labels)}")
    print(f"沒有對應圖片的標註：{len(orphan_labels)}")

    print("-" * 75)

    for class_id, name in enumerate(EXPECTED_NAMES):

        count = class_counts[class_id]

        ratio = (
            count / total_objects * 100
            if total_objects else 0
        )

        print(
            f"[{class_id}] {name:<15} | "
            f"物件數：{count:6d} | "
            f"比例：{ratio:.2f}%"
        )

    print("=" * 75)

    if missing_labels:

        print("\n缺少標註的圖片範例：")

        for filename in missing_labels[:10]:
            print(filename)

        print("警告：請確認這些圖片是否為刻意加入的背景圖片。")

    if orphan_labels:

        print("\n沒有對應圖片的標註範例：")

        for filename in orphan_labels[:10]:
            print(filename)

    # 補充資料必須成對，避免把忘記標註的圖片當成空餐盒。
    if supplemental and (missing_labels or orphan_labels):
        raise ValueError("補充訓練圖片與標註必須一一對應")

    if invalid_labels:

        print("\n錯誤標註範例：")

        for filename in invalid_labels[:10]:
            print(filename)

        raise ValueError("資料集存在錯誤標註，請修正後再訓練")

    if total_objects == 0:
        raise ValueError("訓練集沒有有效標註")

    if not supplemental and class_counts[3] == 0:
        raise ValueError("訓練資料集內沒有蛋類標註")

    print("\n資料集格式檢查完成！")


def print_per_class_metrics(
    metrics,
    class_names: dict[int, str]
) -> None:
    """分別列出主食、肉類、蔬菜和蛋的辨識成績。"""

    box = metrics.box

    class_indices = {
        int(class_id): i
        for i, class_id in enumerate(box.ap_class_index)
    }

    print("\n" + "=" * 85)
    print("各類別偵測指標明細")
    print("=" * 85)

    for class_id, cname in sorted(class_names.items()):

        if class_id not in class_indices:

            print(
                f"[{class_id}] {cname:<14} | "
                "N/A（此類別沒有可用的評估指標）"
            )

            continue

        idx = class_indices[class_id]

        precision, recall, map50, map95 = box.class_result(idx)

        print(
            f"[{class_id}] {cname:<14} | "
            f"P: {precision:.4f} | "
            f"R: {recall:.4f} | "
            f"mAP50: {map50:.4f} | "
            f"mAP50-95: {map95:.4f}"
        )

    print("=" * 85)


def main():
    """準備資料、訓練模型並評估結果。加上 --supplement 可使用補充照片。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--supplement", action="store_true", help="加入額外蛋類及餐後照片")
    parser.add_argument("--root", type=Path, default=CLEAN_DATASET_DIR, help="訓練用的資料集")
    parser.add_argument("--name", default=RUN_NAME, help="這次訓練的名稱")
    parser.add_argument("--project", type=Path, default=Path(PROJECT_DIR), help="訓練結果的存放位置")
    args = parser.parse_args()
    extra = SUPPLEMENT_DIR if args.supplement else None
    run_name = f"{args.name}_supplement" if extra else args.name

    # ================= 確認資料集 =================

    dataset_path = args.root

    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"找不到資料集資料夾：{dataset_path.resolve()}"
        )

    if extra:
        check_training_dataset(extra, supplemental=True)
    yaml_path = prepare_data_yaml(dataset_path, supplement=extra)

    # 檢查新增蛋類後的訓練資料集
    check_training_dataset(dataset_path)

    # 清除舊的訓練標註快取
    cache_files = [
        dataset_path / "train" / "labels.cache",
        dataset_path / "train" / "images.cache",
    ]

    for cache_file in cache_files:

        if cache_file.is_file():

            cache_file.unlink()

            print(f"已清除舊快取：{cache_file}")

    # 確認 YOLO11n 權重存在
    if not Path(MODEL_WEIGHTS).is_file():
        raise FileNotFoundError(
            f"找不到 YOLO11n 模型權重：{MODEL_WEIGHTS}"
        )

    # ================= 選擇運算裝置 =================

    device = 0 if torch.cuda.is_available() else "cpu"

    print("\n" + "=" * 60)
    print("YOLO11n 便當食物辨識模型－清理版四類食物（COCO 預訓練權重）")
    print("=" * 60)

    print(f"資料集位置：{dataset_path}")
    print(f"設定檔位置：{yaml_path}")
    print(f"模型權重：{MODEL_WEIGHTS}")
    print(f"訓練名稱：{run_name}")
    print(f"最大訓練輪數：{EPOCHS}")
    print(f"Early Stopping：{PATIENCE}")
    print(f"圖片大小：{IMGSZ} x {IMGSZ}")
    print(f"多尺度範圍：±{MULTI_SCALE:.0%}")
    print(f"Batch Size：{BATCH_SIZE}")
    print(f"Optimizer：{OPTIMIZER}")
    print(f"初始學習率：{LR0}")
    print(f"最終學習率倍率：{LRF}")
    print(f"目標最終學習率：{LR0 * LRF:.8f}")
    print(f"Bias 暖身學習率：{WARMUP_BIAS_LR}")
    print(f"Mosaic：{MOSAIC}")
    print(f"Close Mosaic：{CLOSE_MOSAIC}")
    print(f"使用裝置：{device}")

    if torch.cuda.is_available():

        gpu_name = torch.cuda.get_device_name(0)

        gpu_memory = (
            torch.cuda.get_device_properties(0).total_memory
            / 1024 ** 3
        )

        print(f"GPU：{gpu_name}")
        print(f"GPU 記憶體：{gpu_memory:.2f} GB")

    else:
        print("警告：目前使用 CPU 訓練，速度可能較慢。")

    print("=" * 60 + "\n")

    # ================= 載入 YOLO11n 模型 =================

    model = YOLO(MODEL_WEIGHTS)

    # ================= 正式訓練 =================

    results = model.train(

        # 資料集與基本參數
        data=str(yaml_path),
        epochs=EPOCHS,
        patience=PATIENCE,
        imgsz=IMGSZ,
        batch=BATCH_SIZE,

        # 優化器與學習率
        optimizer=OPTIMIZER,
        lr0=LR0,
        lrf=LRF,
        cos_lr=COS_LR,
        weight_decay=WEIGHT_DECAY,
        warmup_epochs=WARMUP_EPOCHS,
        warmup_bias_lr=WARMUP_BIAS_LR,

        # 資料增強
        hsv_h=HSV_H,
        hsv_s=HSV_S,
        hsv_v=HSV_V,
        degrees=DEGREES,
        translate=TRANSLATE,
        scale=SCALE,
        multi_scale=MULTI_SCALE,
        fliplr=FLIPLR,
        flipud=FLIPUD,
        mosaic=MOSAIC,
        mixup=MIXUP,
        close_mosaic=CLOSE_MOSAIC,

        # 硬體與效能
        device=device,
        workers=WORKERS,
        cache=CACHE,
        amp=AMP and torch.cuda.is_available(),

        # 模型訓練設定
        pretrained=True,
        resume=False,
        seed=SEED,
        deterministic=True,

        # 儲存與驗證
        save=True,
        save_period=SAVE_PERIOD,
        val=True,
        plots=True,
        verbose=True,

        # 輸出資料夾
        project=str(args.project.resolve()),
        name=run_name,
        exist_ok=False,
    )

    # ================= 訓練結果 =================

    save_dir = Path(results.save_dir)

    # best.pt 是驗證表現最好的版本，last.pt 是最後一輪的版本。
    best_weights = save_dir / "weights" / "best.pt"
    last_weights = save_dir / "weights" / "last.pt"

    print("\n" + "=" * 60)
    print("清理版訓練完成！")
    print("=" * 60)

    print(f"訓練結果：{save_dir}")
    print(f"最佳權重：{best_weights}")
    print(f"最後權重：{last_weights}")

    if not best_weights.is_file():
        raise FileNotFoundError(
            f"找不到訓練完成的最佳權重：{best_weights}"
        )

    # ================= 最終模型評估 =================

    if RUN_TEST_VAL:

        with open(yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        raw_names = cfg.get("names", {})

        if isinstance(raw_names, dict):

            class_names = {
                int(k): str(v)
                for k, v in raw_names.items()
            }

        else:

            class_names = {
                i: str(v)
                for i, v in enumerate(raw_names)
            }

        split_to_eval = "test" if "test" in cfg else "val"

        print(
            f"\n開始使用 best.pt "
            f"於 [{split_to_eval}] 資料集進行評估..."
        )

        val_model = YOLO(str(best_weights))

        metrics = val_model.val(
            data=str(yaml_path),
            split=split_to_eval,
            imgsz=IMGSZ,
            batch=BATCH_SIZE,
            device=device,
            workers=WORKERS,
            plots=True,
            project=str(save_dir),
            name=f"final_{split_to_eval}",
            exist_ok=False,
        )

        print("\n" + "=" * 60)
        print(f"清理版最終模型評估結果：{split_to_eval}")
        print("=" * 60)

        print(f"Precision： {metrics.box.mp:.4f}")
        print(f"Recall：    {metrics.box.mr:.4f}")
        print(f"mAP50：     {metrics.box.map50:.4f}")
        print(f"mAP50-95：  {metrics.box.map:.4f}")

        print_per_class_metrics(metrics, class_names)

        # ================= 蛋類專項評估 =================

        egg_id = 3

        class_indices = {
            int(class_id): i
            for i, class_id in enumerate(
                metrics.box.ap_class_index
            )
        }

        if egg_id in class_indices:

            idx = class_indices[egg_id]

            p, r, map50, map95 = metrics.box.class_result(idx)

            print("\n" + "=" * 60)
            print("蛋類強化專項評估")
            print("=" * 60)

            print(f"Egg Precision： {p:.4f}")
            print(f"Egg Recall：    {r:.4f}")
            print(f"Egg mAP50：     {map50:.4f}")
            print(f"Egg mAP50-95：  {map95:.4f}")

            print("=" * 60)

    print("\n所有訓練及評估流程完成！")


if __name__ == "__main__":
    main()
