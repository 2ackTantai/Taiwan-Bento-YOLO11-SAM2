from pathlib import Path
import yaml
from ultralytics import YOLO
import torch


# ================= 設定區（V6 滷蛋資料強化） =================

DATASET_DIR = Path(__file__).resolve().parent.parent

# 沿用 V5 的起始權重（V3）與訓練參數，使用已加入滷蛋圖片的訓練集。
# resume=False 表示重新開始計算輪數，不接續 V3 的優化器狀態。
MODEL_WEIGHTS = str(
    DATASET_DIR / "weights" / "best.pt"
)

# 基本訓練參數
EPOCHS = 40
PATIENCE = 15
LR0 = 0.0005
LRF = 0.01
CLOSE_MOSAIC = 10
IMGSZ = 640
BATCH_SIZE = 16

# 優化器設定
OPTIMIZER = "AdamW"
WEIGHT_DECAY = 0.0005
WARMUP_EPOCHS = 3.0
WARMUP_BIAS_LR = 0.1
COS_LR = True

# 資料增強設定
HSV_H = 0.01
HSV_S = 0.3
HSV_V = 0.2
DEGREES = 5.0
TRANSLATE = 0.1
SCALE = 0.3
FLIPLR = 0.5
FLIPUD = 0.0
MOSAIC = 0.5
MIXUP = 0.0

# 系統設定
WORKERS = 0
CACHE = False
AMP = True
SEED = 42
SAVE_PERIOD = 10

# 輸出位置
PROJECT_DIR = str(DATASET_DIR / "runs" / "bento_foodseg")
RUN_NAME = "yolo11n_v6_braised_egg_from_v3_640"

# 訓練完成後進行最終測試
RUN_TEST_VAL = True

# 六種類別設定
EXPECTED_NAMES = [
    "rice_staple",
    "meat",
    "vegetable",
    "egg",
    "soy_tofu",
    "seafood",
]

# ==========================================================


def prepare_data_yaml(dataset_dir: Path) -> Path:
    """讀取原始 YAML，並重新設定資料集路徑。"""

    src_yaml = dataset_dir / "data.yaml"

    if not src_yaml.is_file():
        alt_yaml = dataset_dir / "data"

        if alt_yaml.is_file():
            src_yaml = alt_yaml
        else:
            raise FileNotFoundError(
                f"找不到 data.yaml 或 data 檔於：{dataset_dir}"
            )

    with open(src_yaml, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    root_abs = dataset_dir.resolve()
    data["path"] = root_abs.as_posix()

    train_candidate = root_abs / "train" / "images"
    valid_candidate = root_abs / "valid" / "images"
    val_candidate = root_abs / "val" / "images"
    test_candidate = root_abs / "test" / "images"

    # 設定訓練集
    if train_candidate.is_dir():
        data["train"] = "train/images"
    else:
        raise FileNotFoundError(
            f"找不到訓練集：{train_candidate}"
        )

    # 設定驗證集
    if valid_candidate.is_dir():
        data["val"] = "valid/images"

    elif val_candidate.is_dir():
        data["val"] = "val/images"

    else:
        raise FileNotFoundError("找不到驗證集資料夾")

    # 設定測試集
    if test_candidate.is_dir():
        data["test"] = "test/images"
    else:
        data.pop("test", None)

    # 確認類別設定
    names = data.get("names", [])

    if not names:
        raise ValueError("data.yaml 缺少 names 類別設定")

    if data.get("nc", len(names)) != len(names):
        raise ValueError("data.yaml 的 nc 與 names 數量不一致")

    # 確認六種類別及 ID 順序正確
    if isinstance(names, dict):

        names_dict = {
            int(k): str(v)
            for k, v in names.items()
        }

        if set(names_dict) != set(range(len(EXPECTED_NAMES))):
            raise ValueError("data.yaml 的類別 ID 設定錯誤")

        actual_names = [
            names_dict[i]
            for i in range(len(EXPECTED_NAMES))
        ]

    else:
        actual_names = list(names)

    if actual_names != EXPECTED_NAMES:
        raise ValueError(
            f"資料集類別或順序不一致：{actual_names}"
        )

    # 輸出修正後的 YAML
    resolved_yaml = root_abs / "resolved_data.yaml"

    with open(resolved_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(
            data,
            f,
            allow_unicode=True,
            sort_keys=False
        )

    return resolved_yaml


def check_training_dataset(dataset_dir: Path) -> None:
    """檢查訓練圖片及標註，並統計各類別數量。"""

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
    print("V6 訓練資料集檢查")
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

    if invalid_labels:

        print("\n錯誤標註範例：")

        for filename in invalid_labels[:10]:
            print(filename)

        raise ValueError("資料集存在錯誤標註，請修正後再訓練")

    if total_objects == 0:
        raise ValueError("訓練集沒有有效標註")

    if class_counts[3] == 0:
        raise ValueError("訓練資料集內沒有蛋類標註")

    print("\n資料集格式檢查完成！")


def print_per_class_metrics(
    metrics,
    class_names: dict[int, str]
) -> None:
    """印出每個類別的偵測指標。"""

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

    # ================= 確認資料集 =================

    dataset_path = Path(DATASET_DIR)

    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"找不到資料集資料夾：{dataset_path.resolve()}"
        )

    yaml_path = prepare_data_yaml(dataset_path)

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

    # 確認 V3 權重存在
    if not Path(MODEL_WEIGHTS).is_file():
        raise FileNotFoundError(
            f"找不到 V3 模型權重：{MODEL_WEIGHTS}"
        )

    # ================= 選擇運算裝置 =================

    device = 0 if torch.cuda.is_available() else "cpu"

    print("\n" + "=" * 60)
    print("YOLO11n 便當食物辨識模型－V6 滷蛋資料強化（繼承 V3）")
    print("=" * 60)

    print(f"資料集位置：{dataset_path}")
    print(f"設定檔位置：{yaml_path}")
    print(f"模型權重：{MODEL_WEIGHTS}")
    print(f"最大訓練輪數：{EPOCHS}")
    print(f"Early Stopping：{PATIENCE}")
    print(f"圖片大小：{IMGSZ} x {IMGSZ}")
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

    # ================= 載入 V3 模型 =================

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
        project=PROJECT_DIR,
        name=RUN_NAME,
        exist_ok=False,
    )

    # ================= 訓練結果 =================

    save_dir = Path(results.save_dir)

    best_weights = save_dir / "weights" / "best.pt"
    last_weights = save_dir / "weights" / "last.pt"

    print("\n" + "=" * 60)
    print("V6 微調完成！")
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
        print(f"V6 最終模型評估結果：{split_to_eval}")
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

            if split_to_eval == "test":

                # V3 原始測試結果
                old_precision = 0.8283
                old_recall = 0.4487
                old_map50 = 0.6582
                old_map95 = 0.3880

                print("\n與 V3 原始模型測試結果比較：")

                print(
                    f"Precision："
                    f"{(p - old_precision) * 100:+.2f} 百分點"
                )

                print(
                    f"Recall："
                    f"{(r - old_recall) * 100:+.2f} 百分點"
                )

                print(
                    f"mAP50："
                    f"{(map50 - old_map50) * 100:+.2f} 百分點"
                )

                print(
                    f"mAP50-95："
                    f"{(map95 - old_map95) * 100:+.2f} 百分點"
                )

            print("=" * 60)

    print("\n所有訓練及評估流程完成！")


if __name__ == "__main__":
    main()
