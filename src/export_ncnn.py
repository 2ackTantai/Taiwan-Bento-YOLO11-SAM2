"""把 YOLO 模型轉成 NCNN 格式，供支援 NCNN 的裝置使用。"""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from ultralytics import YOLO


if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import IMGSZ, WEIGHTS_DIR as OUTPUT_DIR, YOLO_MODEL as WEIGHTS_PATH


def main():
    """匯出 YOLO 模型並印出儲存位置。SAM2 需要另外準備。"""
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"找不到權重：{WEIGHTS_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    version_name = WEIGHTS_PATH.stem.removeprefix("bento_")
    name = f"{version_name}_{IMGSZ}_ncnn_model"
    export_path = OUTPUT_DIR / name
    version = 2
    # 已有同名資料夾就換下一個編號，保留舊版本。
    while export_path.exists():
        export_path = OUTPUT_DIR / f"{version_name}_{IMGSZ}_{version}_ncnn_model"
        version += 1

    # Ultralytics 會在來源權重旁匯出，使用暫存副本隔離中間檔。
    with TemporaryDirectory(dir=OUTPUT_DIR) as tmp:
        source = copyfile(WEIGHTS_PATH, Path(tmp) / WEIGHTS_PATH.name)
        # 用暫存的模型副本匯出，只把最後要部署的資料夾搬到輸出位置。
        model = YOLO(str(source))
        result = model.export(format="ncnn", imgsz=IMGSZ, batch=1, device="cpu")
        Path(result).rename(export_path)

    print(f"模型轉換完成：{export_path}")


if __name__ == "__main__":
    main()
