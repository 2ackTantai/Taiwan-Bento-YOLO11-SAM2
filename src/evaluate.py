from ultralytics import YOLO
import torch

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATASET_DIR, IMGSZ, RUNS_DIR, YOLO_MODEL as WEIGHTS_PATH
from src.dataset import prepare_data_yaml


def main():
    data_yaml = prepare_data_yaml(DATASET_DIR)
    if not (DATASET_DIR / "test/images").is_dir():
        raise FileNotFoundError(DATASET_DIR / "test/images")
    device = 0 if torch.cuda.is_available() else "cpu"

    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"請先訓練四類模型或指定四類權重：{WEIGHTS_PATH}")
    model = YOLO(str(WEIGHTS_PATH))

    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=IMGSZ,
        batch=16,
        device=device,
        workers=0,
        plots=True,
        project=str(RUNS_DIR / "evaluation"),
        name=f"{WEIGHTS_PATH.stem}_test",
        exist_ok=False,
    )

    print("\n========== 整體評估結果 ==========")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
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
