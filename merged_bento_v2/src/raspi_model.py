from pathlib import Path
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

WEIGHTS_PATH = (
    PROJECT_DIR
    / "runs"
    / "bento_foodseg"
    / "yolo11n_full_640"
    / "weights"
    / "vbest.pt"
)

IMGSZ = 640


def main():

    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(
            f"找不到權重：{WEIGHTS_PATH}"
        )

    model = YOLO(str(WEIGHTS_PATH))

    model.info()

    export_path = model.export(
        format="ncnn",
        imgsz=IMGSZ,
        batch=1,
        half=False,
        device="cpu"
    )

    print(f"模型轉換完成：{export_path}")


if __name__ == "__main__":
    main()