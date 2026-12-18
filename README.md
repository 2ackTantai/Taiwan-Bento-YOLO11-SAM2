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
python -m src.single_detect
python -m src.test_sam2
```

第一行使用內建的 `img/img.png` 並輸出文字結果。其餘指令需要圖形桌面。最後一行用滑鼠框選區域測試 SAM2。

在 `src/config.py` 集中管理模型、圖片、資料集與偵測參數。

| 用途 | 檔案 |
| --- | --- |
| 偵測、獨立評估、NCNN 匯出 | `weights/bento_v7.pt` |
| SAM2 分割 | `weights/sam2.1_t.pt` |
| 微調初始權重 | `weights/best.pt` |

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

訓練和評估優先讀取資料集內的 `data.yaml`，缺少時使用 `configs/data.yaml`。兩者都會驗證類別順序並依實際目錄重建 `datasets/bento/resolved_data.yaml`。類別 ID 依序為 0 rice_staple、1 meat、2 vegetable、3 egg。

```sh
python -m src.train
python -m src.evaluate
```

訓練預設最多 40 個 epoch，批次大小 16。可在 `src/train.py` 調整。結果保存在 `runs/bento_foodseg/`，訓練後會評估新模型。獨立評估使用設定中的 V7，結果寫入 `runs/evaluation/`。要採用新模型，將新權重以新檔名放進 `weights/`，更新 `YOLO_MODEL` 和 `.gitignore` 的權重例外清單。

## NCNN 匯出與測試

```sh
python -m pip install -r requirements-ncnn.txt
python -m src.export_ncnn
python -m unittest discover -s tests -v
python -m pip check
```

匯出工具只轉換 YOLO，預設使用 CPU、640 × 640、batch 1。將完整的 `weights/v7_640_ncnn_model/` 複製到部署裝置。若目錄已存在，匯出會自動加上數字尾碼，請以終端機最後印出的路徑為準。SAM2 仍需自己的執行環境與權重。
