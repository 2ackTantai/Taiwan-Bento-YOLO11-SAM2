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

## Quality checks

Both `PASS` and `WARNING` release areas for downstream comparisons. Same-class overlap counts once and triggers a warning. For each raw mask, overlap with other classes below 15% is acceptable, 15–35% triggers a warning, and more than 35% requires `REVIEW`.

Up to two detections within 0.05 above their class thresholds trigger a warning. More require review. Image quality issues, missing expected classes, invalid masks and low SAM2 scores still block automatic use. These thresholds are heuristics and need validation on your camera setup.

The default menu expects staples, meat and vegetables. Eggs are optional and are still measured when detected. To require eggs as well, specify the full menu.

```sh
python -m src.main img/img.png --no-gui --expected rice_staple meat vegetable egg
```

`src.main.analyze_image(frame)` returns `(items, report)`. Use `report["auto_areas"]` for downstream comparisons. It is `None` on review. Missing or disabled tray detection uses the full image without a quality penalty. Diagnostic masks remain available in `items`. A missing detection alone cannot establish that a portion was eaten.

## Before-and-after comparison

```sh
python -m src.compare before.jpg after.jpg
python -m src.compare before.jpg after.jpg --pick
python -m src.compare before.jpg after.jpg --model path/to/best.pt
```

This reports the visible area of each food class left after the meal:

```text
remaining % = (after food area / after tray area) / (before food area / before tray area) x 100
```

Dividing by the tray area cancels differences in camera distance, so both photos must show the same tray.

| Mode | Use it when | Corrects |
| --- | --- | --- |
| Default | The tray is rectangular and shot from directly above | Distance and small rotations |
| `--pick` | The default frame is wrong or the photo is tilted. Click the four tray corners in each photo | Distance, rotation and tilt |
| `--before-corners` and `--after-corners` | Same as `--pick`, with coordinates given as `X1 Y1 X2 Y2 X3 Y3 X4 Y4` | Distance, rotation and tilt |
| `--fixed-camera` | The camera never moved, or the container is round | Nothing |

Check that the yellow frame follows the same tray edge in both halves of the saved image. If the detector picks the outer rim in one photo and an inner edge in the other, every percentage is wrong.

Assumptions and limits:

- Area is not weight. Thickness is unknown, so food eaten from the top of a pile can still show 100%.
- Food hidden under other food is not counted in either photo.
- Tray corners are treated as one flat plane. Food well below or above the rim is slightly mis-scaled when the camera distance changes.
- A class found before but not after is left blank, because the detector may have missed it. After checking the photo, add `--eaten meat` to count it as 0%.
- Results from a photo marked `REVIEW` are printed for reference only. Values above 110% also need review.
- Detection thresholds were tuned for V9. Tune them again before relying on another model.

The annotated image and a JSON report are saved in `outputs/compare/`. Use `--expected` to list the foods in the original meal.

## V9 threshold search

Run `python -m src.tune_v9` on the cleaned validation split. The sweep tests 512, 640 and 768 pixels, NMS IoU of 0.35, 0.45 and 0.60, and confidence from 0.05 to 0.90 in 0.05 steps. Each class gets its own F1 optimum. Mean class F1 selects the size and NMS setting. Predictions match same-class labels one-to-one at box IoU of at least 0.50.

Results go to `outputs/v9_tuning/`. The sweep leaves configuration and test data unchanged.

- `grid.csv` lists class and pooled metrics. Each size and NMS pair shares a timed prediction pass at 0.05 confidence.
- `comparison.csv` measures the original and selected profiles in separate passes. Timing covers single-image YOLO prediction through box transfer to CPU, excluding disk I/O, tray cropping and SAM2.
- `best.json` records the selected thresholds. Validate on held-out photos before deployment.

Run `python -m src.tune_v9 --test` to compare the original and configured profiles on the clean test split. It prints metrics without tuning or writing files.

## Interactive previews

| Command | Controls |
| --- | --- |
| `python tests/test_tray_roi.py` | Adjust minimum area, rectangularity, and crop margin. |
| `python tests/test_yolo_detect.py` | Set confidence to zero for class defaults or override all classes. Adjust NMS IoU. |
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

### Supplemental training photos

Keep all photos from one meal or video in the same split. Use only new training sessions for the following commands. The importer checks exact file duplicates but cannot identify every crop or adjacent frame.

```sh
python -m src.label_leftovers after01.jpg after02.jpg
python -m src.train --supplement
```

Press a class ID (0–3), drag a box around each visible portion and press Enter. Use U to undo, S to save, E to confirm an empty tray, or Esc to skip. Include small remnants, partially eaten eggs and empty trays under the same camera setup. Save the original meal photos separately for pairing.

The optional training run adds `datasets/bento_supplement/train/{images,labels}` to the clean training split. Validation and test paths stay unchanged. Small boxes alone do not establish that a meal was partially eaten.

## NCNN export

Run `python -m src.export_ncnn` to export the YOLO detector. Copy the entire output directory printed by the command to the target device. SAM2 requires a separate runtime and weights.
