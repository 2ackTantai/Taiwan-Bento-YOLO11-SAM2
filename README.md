# Taiwan Bento Food Segmentation

YOLO11 detects rice and other staples, meat and seafood, vegetables, and eggs. SAM2 segments each portion and measures its visible area in pixels. Overlapping pixels count once by default. Physical area requires camera calibration.

## Setup

Install Python 3.11 or 3.12 and Git LFS. Run these commands from the repository root in PowerShell.

```powershell
git lfs pull
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Inference

```sh
python -m src.main img/img.png
python -m src.main img/test2.jpg img/test3.jpg --no-gui
```

The pipeline crops a centered rectangular tray when it finds one and otherwise uses the full image. It maps boxes and masks back to the original image. Use `--no-roi` to skip cropping or `--roi X1 Y1 X2 Y2` to set a fixed crop. The right and bottom edges are exclusive.

For before-and-after comparisons, keep the camera distance, angle, and tray position fixed. Cropping does not correct perspective.

Model paths, the default image, and detection thresholds are in [src/config.py](src/config.py). Inference uses `weights/bento_v9.pt` and `weights/sam2.1_t.pt`.

## Interactive previews

| Command | Controls |
| --- | --- |
| `python tests/test_tray_roi.py` | Adjust minimum area, rectangularity, and crop margin. |
| `python tests/test_yolo_detect.py` | Adjust confidence and IoU thresholds. |
| `python tests/test_sam2_segment.py` | Drag a box, press Enter to confirm, then Esc to segment. Toggle overlap removal or press R to reselect. |

Append an image path to preview a different photo. Press Q or Esc to close the results. Slider changes apply only to the current session.

Run all unit tests without opening windows.

```sh
python -m unittest discover -s tests -v
```

## Training and evaluation

Datasets are excluded from Git. Place the cleaned dataset in `datasets/bento_clean/` with `train/`, `valid/` (or `val/`), and `test/` splits. Each split needs `images/` and `labels/` directories with matching filenames. Use YOLO bounding boxes and keep variants of the same source image in one split.

| ID | Class | Includes |
| --- | --- | --- |
| 0 | `rice_staple` | Rice and other staples |
| 1 | `meat` | Meat and seafood |
| 2 | `vegetable` | Vegetables |
| 3 | `egg` | Eggs |

```sh
python -m src.train
python -m src.evaluate
python -m src.evaluate --weights path/to/best.pt
```

Training starts from `weights/yolo11n.pt` and evaluates the best checkpoint. Standalone evaluation defaults to V9. Use `--reference` for a spot check on `datasets/real_bento_test/` and the full test split for model comparisons.

## NCNN export

Run `python -m src.export_ncnn` to export the YOLO detector. Copy the entire output directory printed by the command to the target device. SAM2 requires a separate runtime and weights.
