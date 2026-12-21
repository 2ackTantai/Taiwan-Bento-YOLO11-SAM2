# Taiwan Bento YOLO11 + SAM2

用 YOLO11 偵測飯、肉、蔬菜與蛋，再用 SAM2 分割並計算像素面積。預設會扣除重疊區域。輸出面積單位為 px²，換算實際面積需要額外校正。

## 安裝

從專案根目錄執行以下指令。Windows CPU 驗證環境使用 Python 3.11，直接依賴版本記錄於 `requirements.txt`。先安裝 Git LFS 並下載權重。

```powershell
git lfs pull
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

已有虛擬環境時，啟用該環境即可。Linux 可用 `python3.11 -m venv .venv` 和 `source .venv/bin/activate`。

## 辨識

```sh
python -m src.main --no-gui
python -m src.main img/test2.jpg img/test3.jpg
```

第一行使用內建的 `img/img.png` 並輸出文字結果。第二行需要圖形桌面。

### 獨立測試與視覺化

在 VS Code 直接執行下列任一測試檔即可開啟預覽。預設圖片是 `img/img.png`，也可以在檔名後指定圖片路徑。保留原有的 `--demo` 用法。

```sh
python tests/test_tray_roi.py
python tests/test_yolo_detect.py img/img.png
python tests/test_sam2_segment.py
```

| 視窗 | 操作 |
| --- | --- |
| Tray ROI | 左側檢查原圖定位框，右側檢查裁切結果。滑桿依序調整最小面積占比、輪廓面積占外接矩形的比例下限、裁切邊距。找不到合適的裁切區時顯示原圖。 |
| YOLO11 | 調整 Confidence 和 IoU 百分比後重新偵測。終端機列出類別、信心度與原圖座標。 |
| SAM2 | 拖曳滑鼠框選，按 Enter 或空白鍵確認每個框，再按 Esc 完成。左側顯示分割結果，右側比較裁切圖與遮罩。切換 Remove overlap 比較扣除重疊前後的面積，按 R 重新框選。 |

結果視窗按 Q 或 Esc 離開。滑桿只影響當次預覽，不會寫入設定檔。ROI 與 YOLO 分別使用完整原圖，SAM2 使用手動框。完整流程請執行 `python -m src.main`。

單檔加上 `--unit` 可只跑單元測試。以下指令依序執行全部單元測試與三個無視窗預覽。

```sh
python -m unittest discover -s tests -v
python tests/test_tray_roi.py --no-gui
python tests/test_yolo_detect.py --no-gui
python tests/test_sam2_segment.py --bbox 564 118 754 311 --no-gui
```

### 餐盒 ROI 裁切

`src.main` 預設先用 OpenCV 尋找包住畫面中心、外框完整的矩形餐盒，四周各保留約 5% 邊距，再把同一張裁切圖交給 YOLO11 和 SAM2。結果視窗中青色外框表示裁切區，偵測框和遮罩已映回原圖。面積仍以原圖像素計算。

```powershell
python -m src.main img/img.png --roi 57 85 1146 822
python -m src.main img/img.png --no-roi --no-gui
```

`--roi X1 Y1 X2 Y2` 使用原圖左上角及右下角座標，不含右下界。固定攝影機拍攝餐前餐後照片時，建議先確認兩張圖片的尺寸、餐盒位置一致，再套用同一組座標。程式也可直接接收 OpenCV BGR 影像，使用 `process_image(frame)` 自動定位、`process_image(frame, roi=(x1, y1, x2, y2))` 固定範圍或 `process_image(frame, roi=None)` 停用。

自動定位依輪廓判斷，傾斜、圓形、多餐盒或其他矩形物體都可能造成漏判或誤判。找不到合適外框時會使用整張圖。這項裁切不會校正透視或拍攝距離。

在 `src/config.py` 集中管理模型、圖片、資料集與偵測參數。

| 用途 | 檔案 |
| --- | --- |
| 偵測、獨立評估、NCNN 匯出 | `weights/bento_v9.pt` |
| SAM2 分割 | `weights/sam2.1_t.pt` |
| 訓練初始權重（COCO 預訓練） | `weights/yolo11n.pt` |

## 資料集與訓練

資料集不隨 Git 提供。把已合併的資料放在以下位置，每張圖的標註使用同名的 YOLO 偵測格式文字檔。

```text
datasets/bento/
├── train/
│   ├── images/
│   └── labels/
├── valid/           # 同樣包含 images/ 與 labels/，也支援 val/
└── test/            # 獨立評估需要這個分割
    ├── images/
    └── labels/
```

若從原始資料重建，將 `merged_bento_foodseg/` 與 `bento_data/` 放在專案根目錄，兩者都須包含 `data.yaml` 和上述三組資料。執行 `python -m src.merge` 會建立 `datasets/bento/`，已有該目錄時會停止以保護資料。另可用 `python -m src.extract_egg` 從根目錄的 `egg_dataset/` 篩選蛋類至 `egg_dataset_filtered/`。

### 清理版訓練與評估

原始資料保留在 `datasets/bento/`。訓練和獨立評估使用 `datasets/bento_clean/`，目錄結構相同。這兩份資料與 `datasets/real_bento_test/` 都不隨 Git 提供。若換電腦，請一併複製清理版與範例檢查集。程式會重新產生含本機路徑的 `resolved_data.yaml`。原始合併工具不會自動重建清理版。

```sh
python -m src.train
python -m src.evaluate
python -m src.evaluate --reference
```

V9 使用 `datasets/bento_clean/` 和 COCO 預訓練權重 `weights/yolo11n.pt` 開始新一輪訓練。預設 640、批次 16、AdamW、初始學習率 0.001、最多 100 輪，連續 25 輪未改善會提前停止。多尺度範圍為 ±15%，隨機縮放幅度為 0.2，Mosaic 機率為 0.25。輸出位於 `runs/bento_foodseg/yolo11n_v9_clean_from_coco_640*/`。訓練結束後自動評估本輪最佳權重，正式推論使用 V9。

獨立評估預設使用 V9，也可加上 `--weights` 指定新的 best.pt。`--reference` 只檢查六張已補標範例，用來查看實際辨識情形。部分範例的同圖版本曾參與 V8 訓練，不能當作對 V8 的獨立泛化測試。清理過程以 V7 協助篩選可疑圖片，分割和難度均有改變，分數只適合在相同清理版上比較。

### 標註規則

所有目標都應標出，使用 YOLO 偵測格式。0 是飯或主食，1 是肉與海鮮，2 是蔬菜，3 是蛋。同一份連續食物用一個緊貼可見範圍的框。相連的炸排切片視作一份，分隔的配菜或被遮擋後分離的飯分區標註，蛋依獨立可見部分標註。避免將整份餐盒或其他食物框成蛋。無法可靠判讀的圖片先隔離。

本機修正決策、裁切座標與核對圖存於 `outputs/repair/`。新增圖片前先依原始照片或影片分組，再切分訓練、驗證及測試集，避免同來源增強圖跨組。

## NCNN 匯出與測試

```sh
python -m pip install -r requirements-ncnn.txt
python -m src.export_ncnn
python -m unittest discover -s tests -v
python -m pip check
```

匯出工具只轉換 YOLO，預設使用 CPU、640 × 640、batch 1。將完整的 `weights/v9_640_ncnn_model/` 複製到部署裝置。若目錄已存在，匯出會自動加上數字尾碼，請以終端機最後印出的路徑為準。SAM2 仍需自己的執行環境與權重。
