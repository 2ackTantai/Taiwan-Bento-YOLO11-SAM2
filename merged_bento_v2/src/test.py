from pathlib import Path
from ultralytics import YOLO
import torch

BASE_DIR = Path(__file__).resolve().parent.parent

WEIGHTS_PATH = (
    BASE_DIR / "runs" / "bento_foodseg"
    / "yolo11n_v7_four_classes_from_v3_640"
    / "weights" / "best.pt"
)

DATA_YAML = BASE_DIR / "resolved_data.yaml"


def main():
    device = 0 if torch.cuda.is_available() else "cpu"

    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"請先訓練四類模型或指定四類權重：{WEIGHTS_PATH}")
    model = YOLO(str(WEIGHTS_PATH))

    metrics = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=640,
        batch=16,
        device=device,
        workers=0,
        plots=True,
        project=str(BASE_DIR / "runs" / "evaluation"),
        name="v7_test",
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
