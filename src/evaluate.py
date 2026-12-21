"""用測試圖片檢查 YOLO 的辨識結果，列出整體和各類食物的成績。"""

import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO
import torch

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CLEAN_DATASET_DIR, EXPECTED_NAMES, IMGSZ, REFERENCE_DIR, RUNS_DIR, YOLO_MODEL
from src.dataset import prepare_data_yaml


def main():
    """預設評估清理版測試集。加上 --reference 可改用少量範例圖快速檢查。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", action="store_true", help="檢查六張獨立保留的範例圖")
    parser.add_argument("--weights", type=Path, default=YOLO_MODEL)
    args = parser.parse_args()
    root = REFERENCE_DIR if args.reference else CLEAN_DATASET_DIR
    if not (root / "test/images").is_dir():
        raise FileNotFoundError(root / "test/images")
    if args.reference:
        # 範例集只有測試圖，所以讓設定中的驗證和測試都指向同一批圖片。
        data_yaml = root / "resolved_data.yaml"
        config = dict(path=root.as_posix(), train=None, val="test/images",
                      test="test/images", names=EXPECTED_NAMES, nc=len(EXPECTED_NAMES))
        data_yaml.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    else:
        data_yaml = prepare_data_yaml(root)
    device = 0 if torch.cuda.is_available() else "cpu"

    if not args.weights.is_file():
        raise FileNotFoundError(args.weights)
    model = YOLO(str(args.weights))
    # 模型和資料集的編號必須一致，否則可能拿白飯的預測去比對肉類標註。
    if list(model.names.values()) != EXPECTED_NAMES:
        raise ValueError(f"模型類別與資料集不符：{model.names}")

    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=IMGSZ,
        batch=16,
        device=device,
        workers=0,
        plots=True,
        project=str(RUNS_DIR / "evaluation"),
        name=f"{args.weights.stem}_{root.name}",
        exist_ok=False,
    )

    print("\n========== 整體評估結果 ==========")
    # Precision 看找到的框有多少是正確的，Recall 看實際食物中有多少被找到。
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    # mAP50 用 50% 的框重疊門檻評分。mAP50-95 還會測試更嚴格的門檻。
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")

    print("\n========== 各類別評估結果 ==========")

    for i, class_id in enumerate(metrics.box.ap_class_index):
        name = model.names[int(class_id)]
        p, r, map50, map95 = metrics.box.class_result(i)

        print(
            f"{name:15s} | "
            f"P: {p:.4f} | "
            f"R: {r:.4f} | "
            f"mAP50: {map50:.4f} | "
            f"mAP50-95: {map95:.4f}"
        )


if __name__ == "__main__":
    main()
