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
python -m src.main img_test/test2.jpg img_test/test3.jpg --no-gui
```

Before YOLO runs, the pipeline separates the tray from the table by color and edges, whatever the tray shape or camera direction, and crops to it. It uses the full image when it cannot tell them apart. Food touching the edge of the crop or photo may be incomplete, so the result is marked `REVIEW`. It maps boxes and masks back to the original image. Use `--no-roi` to skip cropping or `--roi X1 Y1 X2 Y2` to set a fixed crop. The right and bottom edges are exclusive.

For before-and-after comparisons, keep the camera distance, angle, and tray position fixed. Cropping does not correct perspective.

```sh
python -m src.compare_meal before.jpg after.jpg --expected rice_staple meat vegetable
```

This adds up each class, scales the after-meal areas to the before-meal photo by tray crop size, and prints the area before, after and eaten, plus the percentage left. It also shows both photos side by side with the converted areas and the table below them; add `--no-gui` to skip the window. Scaling means the two photos may differ in resolution. When the two detected tray crops overlap by at least 95%, the after photo reuses the before crop; otherwise it keeps its own crop and prints a warning. If no tray edge is visible, it uses the whole photo and marks it `REVIEW`, so distance and angle must match. It gives no eaten area when a class is missing from either photo or grows by more than 5% after the meal, for example when a portion was missed. Rice areas include the meat in both photos, because the meat sits on the rice. This is wrong for boxes that hold meat in its own compartment. Areas from photos marked `REVIEW` are for reference only.

Model paths, the default image, and detection thresholds are in [src/config.py](src/config.py). Inference uses `weights/bento_v14.pt` and `weights/sam2.1_t.pt`.

## Quality checks

Both `PASS` and `WARNING` release areas for downstream comparisons. Same-class overlap counts once and triggers a warning. Shared pixels go to the smaller food. For each raw mask, overlap with other classes of 15% or more triggers a warning. Losing more than 35% of a mask to other classes requires `REVIEW`.

Up to two detections within 0.05 above their class thresholds trigger a warning. More require review. Image quality issues, missing expected classes, invalid masks and low SAM2 scores still block automatic use. These thresholds are heuristics and need validation on your camera setup.

All four classes are expected by default. For a known menu, specify the expected classes after the image path.

```sh
python -m src.main img/img.png --no-gui --expected rice_staple meat vegetable
```

`src.main.analyze_image(frame)` returns `(items, report)`. Use `report["auto_areas"]` for downstream comparisons. It is `None` on review, including when tray detection fails, food touches the edge, or cropping is disabled. Diagnostic masks remain available in `items`. A missing detection alone cannot establish that a portion was eaten.

### Model versions

V14 is the default. It uses the same photos and training settings as V13 with corrected labels: each visible rice portion has its own box, and pumpkin and sweet potato count as vegetables. On the corrected labels, mAP50 rises from 0.593 to 0.730 on 30 held-out bentos and from 0.696 to 0.719 on the 622-photo test split. It can still label glass noodles as egg and halved braised eggs as vegetables. The Raspberry Pi programs in `src/raspberry_pi/` use the NCNN export of V14.

V13 adds 166 photos to the V12 data and labels corn as a vegetable. mAP50 on 30 held-out bentos rises from 0.566 to 0.654, and stays level on the 622-photo test split (0.699 to 0.703). It can still label halved braised eggs as rice.

V12 finds whole braised eggs and purple rice more reliably than V9, but can still label halved braised eggs as vegetables. On the original test split it finds slightly fewer eggs (41 of 71, against 45 for V9). See [the comparison](docs/retraining_data.md#重新訓練結果).

To use an older model, set `YOLO_MODEL` to `WEIGHTS_DIR / "bento_v13.pt"`, `"bento_v12.pt"` or `"bento_v9.pt"` in `src/config.py`.

V12, V13 and V14 training photos include images from [food detection by Angie Tseng](https://universe.roboflow.com/angie-tseng-onjl3/food-detection-dhith) on Roboflow Universe, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Labels were remapped to four classes and some were corrected.

## V9 threshold search

The egg threshold (0.35) comes from a V13 sweep on 999 validation photos. The other settings were chosen for V9 and kept, because the full V13 profile missed more meat and rice on 30 held-out bentos. They have not been retuned for V14. The script sweeps whichever model `YOLO_MODEL` names.


Run `python -m src.tune_v9` on the cleaned validation split. The sweep tests 512, 640 and 768 pixels, NMS IoU of 0.35, 0.45 and 0.60, and confidence from 0.05 to 0.90 in 0.05 steps. Each class gets its own F1 optimum. Mean class F1 selects the size and NMS setting. Predictions match same-class labels one-to-one at box IoU of at least 0.50.

Results go to `outputs/v9_tuning/`. The sweep leaves configuration and test data unchanged.

- `grid.csv` lists class and pooled metrics. Each size and NMS pair shares a timed prediction pass at 0.05 confidence.
- `comparison.csv` measures the original and selected profiles in separate passes. Timing covers single-image YOLO prediction through box transfer to CPU, excluding disk I/O, tray cropping and SAM2.
- `best.json` records the selected thresholds. Validate on held-out photos before deployment.

Run `python -m src.tune_v9 --test` to compare the original and configured profiles on the clean test split. It prints metrics without tuning or writing files.

## Interactive previews

| Command | Controls |
| --- | --- |
| `python tests/test_tray_roi.py` | Adjust minimum area and crop margin. |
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

Use `--root`, `--name` and `--project` with `src.train` to train on another cleaned dataset without replacing earlier runs. Training starts from `weights/yolo11n.pt` and evaluates the best checkpoint. Standalone evaluation defaults to V12. Use `--reference` for a spot check on `datasets/real_bento_test/` and the full test split for model comparisons.

### Preparing the dataset

`src.merge` writes `datasets/bento/`. Build the cleaned dataset from it, then commit the manifest so others can confirm they have the same files.

```sh
python -m src.merge
python -m src.clean_dataset build --extra-train egg_dataset_filtered
python -m src.clean_dataset manifest
python -m src.clean_dataset verify
```

Omit `--extra-train` if you have no filtered egg photos. Use `--extra` for a folder already divided into `train/`, `valid/` and `test/`. Review those photos first, since they join the training split.

`build` keeps each source photo in one split (test first, then valid, then train), removes repeated boxes and stops on malformed labels. It finds copies by Roboflow source name and image similarity, so check flipped or re-cropped copies by hand. Boxes labelled as two classes are reported but not changed. Record manual fixes in `configs/clean_overrides.csv`:

```csv
image,action,box,from,to
photo_without_extension,relabel,2,vegetable,egg
photo_without_extension,delete,3,meat,
photo_without_extension,exclude,,,
```

`box` counts from 1 in the source label file. If you already have the `bento_clean` used for V9, do not rebuild it. Run `audit` to look for problems and `manifest` to record it. The manual cleaning behind V9 was never recorded, so `build` cannot recreate that exact dataset.

### Recording per-class results

```sh
python -m src.record_metrics
python -m src.record_metrics --split test --weights path/to/best.pt
```

The first command needs no dataset. It rechecks the photos in `configs/known_failures.csv` and appends to `reports/known_failures.csv`. With `--split`, it also appends precision, recall, F1, AP and what each labelled food was mistaken for to `reports/class_metrics.csv`. Each row carries the weights hash and dataset version, so compare rows only when `split_version` matches.

See [docs/retraining_data.md](docs/retraining_data.md) for the photos needed to fix the egg and dark rice errors.

### Supplemental training photos

Keep all photos from one meal or video in the same split. Use only new training sessions for the following commands. The importer checks exact file duplicates but cannot identify every crop or adjacent frame.

```sh
python -m src.label_leftovers after01.jpg after02.jpg
python -m src.train --supplement
```

Add `--split test` to `src.label_leftovers` to save photos for scoring only. Measure them with `python -m src.record_metrics --root datasets/bento_supplement --split test`.

Press a class ID (0–3), drag a box around each visible portion and press Enter. Use U to undo, S to save, E to confirm an empty tray, or Esc to skip. Include small remnants, partially eaten eggs and empty trays under the same camera setup. Save the original meal photos separately for pairing.

The optional training run adds `datasets/bento_supplement/train/{images,labels}` to the clean training split. Validation and test paths stay unchanged. Small boxes alone do not establish that a meal was partially eaten.

## NCNN export

Run `python -m src.export_ncnn` to export the YOLO detector. Copy the entire output directory printed by the command to the target device. SAM2 requires a separate runtime and weights.
