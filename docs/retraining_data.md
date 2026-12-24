# 重新訓練需要的照片

## 現況

2026-12-24 用 `weights/bento_v9.pt` 重現的結果，可以執行 `python -m src.record_metrics` 重跑：

| 照片 | 食物 | V9 的判斷 |
| --- | --- | --- |
| `img/test4.jpg` | 整顆滷蛋 | vegetable 0.81 |
| `img/test6.jpg` | 切半滷蛋 | vegetable 0.78 |
| `img/test6.jpg` | 紫米飯 | 漏掉（rice_staple 只有 0.12，門檻是 0.25） |

- **調整門檻救不了蛋。** 把信心度門檻降到 0.001，這兩顆蛋的位置仍然沒有任何 egg 候選框。
- **紫米飯也不適合只降門檻。** 同一張照片的烤雞被認成 rice_staple 0.32，分數比紫米飯還高。

### V9 各類別成績

在訓練 V9 的 `bento_clean`（資料版本 `5c99c37b0d4f`，15,072 張）上，用正式辨識門檻量測：

| 分組 | 類別 | 標註數 | P | R | F1 | AP50 | 認成其他類別 | 沒找到 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test（588 張） | rice_staple | 558 | 0.686 | 0.631 | 0.657 | 0.657 | 38 | 168 |
| | meat | 590 | 0.717 | 0.649 | 0.681 | 0.694 | 36 | 171 |
| | vegetable | 1293 | 0.739 | 0.636 | 0.684 | 0.698 | 36 | 432 |
| | egg | 71 | 0.608 | 0.634 | 0.621 | 0.677 | 9 | 17 |
| valid（999 張） | rice_staple | 950 | 0.655 | 0.643 | 0.649 | 0.629 | 79 | 260 |
| | meat | 1063 | 0.701 | 0.608 | 0.651 | 0.633 | 84 | 331 |
| | vegetable | 2573 | 0.739 | 0.620 | 0.674 | 0.688 | 80 | 883 |
| | egg | 116 | 0.593 | 0.414 | 0.487 | 0.433 | 20 | 48 |

test 的資料版本是 `36428be21a42`，valid 是 `ed34f6d57672`。valid 的整體 mAP50 0.596 與 mAP50-95 0.461，和 `bento_v9.pt` 內保存的訓練紀錄相符。

- 訓練集的 egg 標註有 2,175 個，vegetable 有 30,846 個，約差 14 倍。
- 測試集只有 71 個 egg 標註，兩個分組的召回率相差 0.22，所以需要另外補測試照片。
- `audit` 沒有找到跨分組重複、類別衝突或混進訓練集的範例圖。它無法檢查標註的類別是否正確，也看不出有多少蛋是滷蛋。

`src/extract_egg.py` 只收 `hard boiled egg`、`scramble eggs`、`sunny side up`，而且排除同時標有其他食物的照片。滷蛋和「蛋緊鄰配菜」的照片可能因此太少。這仍是推測，需要抽看訓練集的蛋才能確認。

### 原始資料盤點（2026-12-24）

- `datasets/bento` 有 62 張去重後的滷蛋照片沒有收進 `bento_clean`。這些照片只標了蛋，其他食物要先補標。
- valid 和 test 去重後共 186 個蛋框，沒有看到整顆滷蛋，切半滷蛋約 2 個。上表的 egg 成績不能代表滷蛋的表現。
- 從 13,234 個主食框挑出最暗與最偏紫的 574 個來看，紫米 0 張、黑米 1 張、紅米或糙米 4 張、野米或混合米 2 張。
- 模型與標註不一致的框，看完整照片複查後確認 10 個標錯，連同增強版本共修正 13 個框，另有 17 個無法確定而沒有改。V9 是用同一份標註訓練的，所以可能還有沒找到的錯誤。

### 新版資料集 bento_v12

以 `bento_clean` 加上 47 張補標的滷蛋照片與 126 張網路照片建立，資料版本 `5cc728ec129c`，尚未訓練。已依人工檢查修正 8 張滷蛋照片，修正後的標註待確認。V9 在這份資料的 F1：

| 分組 | 照片 | 紫米飯照片 | rice_staple | meat | vegetable | egg |
| --- | --- | --- | --- | --- | --- | --- |
| train | 13,608 | 47 | | | | |
| valid | 1,015 | 8 | 0.643 | 0.648 | 0.674 | 0.591 |
| test | 622 | 18 | 0.632 | 0.676 | 0.678 | 0.647 |

V9 對補標滷蛋的判斷：test 51 顆認對 32 顆、沒找到 17 顆、認成 vegetable 2 顆；valid 45 顆認對 34 顆、沒找到 10 顆、認成 vegetable 1 顆。

V9 對紫米飯的判斷：

| 分組 | 份數 | rice_staple（正確） | 沒找到 | meat | vegetable |
| --- | --- | --- | --- | --- | --- |
| test | 20 | 1 | 12 | 3 | 4 |
| valid | 12 | 0 | 8 | 4 | 0 |

- test 的 18 張紫米飯照片約來自 15 餐，成績只能粗略參考。
- 測試照片已更換，不能和上面的 V9 舊成績直接比較。新舊權重要在同一份 `bento_v12` 上比較。

因此缺的主要是深色米飯。滷蛋先使用現有照片，不必補拍或下載。

## 要拍的照片

張數是建議的起點，不是保證有效的數量。每個「餐」指不同的一份便當，同一餐換角度拍不算新的一餐。

| 優先 | 內容 | 訓練（餐） | 測試（餐） |
| --- | --- | --- | --- |
| 1 | 整顆滷蛋，深褐色、表面反光，放在飯上或緊鄰青菜 | 40 | 10 |
| 1 | 切半滷蛋或水煮蛋，看得到蛋黃，緊鄰高麗菜 | 40 | 10 |
| 1 | 紫米飯、黑米飯，包含圓形紙碗和被筷子遮住的情況 | 40 | 10 |
| 2 | 五穀飯、糙米飯、淋滷汁或肉燥的白飯 | 30 | 8 |
| 2 | 荷包蛋、炒蛋、番茄炒蛋、玉子燒 | 30 | 8 |
| 3 | 容易和蛋混淆的食物：南瓜、地瓜、胡蘿蔔、貢丸、滷豆腐 | 30 | 8 |
| 3 | 容易和深色飯混淆的食物：茄子、海帶、香菇、黑胡椒肉 | 20 | 5 |

拍攝與標註時注意：

- 用實際部署的相機、高度和光線拍攝，另外混入一些手機照片。
- 照片中每一份食物都要標，漏標的蛋會讓模型學到「那不是蛋」。豆製品不標。
- 同一餐的所有照片只能放在同一組，不能同時出現在訓練與測試。
- `img/test4.jpg` 和 `img/test6.jpg` 不可加入訓練，否則就不能用來證明問題已解決。

標註指令：

```sh
python -m src.label_leftovers meal01.jpg meal02.jpg
python -m src.label_leftovers --split test meal90.jpg meal91.jpg
```

## 可用的網路資料集

無法補拍時，先用下列資料集。圖片總數和授權取自 2026-12-24 查到的 Roboflow Universe 頁面。頁面沒有列出各類別數量，下載後才知道有多少張滷蛋和深色米飯。

| 資料集 | 圖片總數 | 需要的類別 | 授權 |
| --- | --- | --- | --- |
| [Chinese food（project-35bif）](https://universe.roboflow.com/project-35bif/chinese-food-v71wa) | 2,382 | Braised egg | CC BY 4.0 |
| [food detection（Angie Tseng）](https://universe.roboflow.com/angie-tseng-onjl3/food-detection-dhith) | 1,596 | black glutinous rice、boiled egg | CC BY 4.0 |
| [food instance segmentation v1.0（NCKU）](https://universe.roboflow.com/ncku-eofym/food-instance-segmentation-v1.0) | 約 1,410 | black rice | 頁面未顯示，下載前要確認 |

CC BY 4.0 要求標示作者。匯入工具會把每張照片的來源寫進 `sources.csv`。

以 YOLOv11 格式下載並解壓縮後執行：

```sh
python -m src.import_photos path/to/chinese-food path/to/food-detection --dry-run
python -m src.import_photos path/to/chinese-food path/to/food-detection
python -m src.train --supplement
```

工具只匯入含有滷蛋、水煮蛋或深色米飯的照片，約兩成留作評分，並略過 `bento_clean` 已有的照片。類別對應在 `configs/import_classes.yaml`。

限制：

- 這些照片的相機、光線和便當盒與實際使用環境不同，改善幅度要量測才知道。
- 滷蛋和水煮蛋是否切半、深色米飯是否包含紫米飯，要看過照片才能確認。

## 還缺的資料

訓練 V9 的 `bento_clean` 已找到並完成量測，目前缺的是上述蛋與深色米飯照片。用同一份資料原樣重新訓練，沒有理由預期這三個錯誤會消失。

## 判斷是否修好

以同一份測試集比較新舊權重，全部符合才更換 `YOLO_MODEL`：

- `reports/known_failures.csv` 的 3 個案例全部答對。
- 補充測試集中，egg 的召回率提高，`seen_as_vegetable` 減少，rice_staple 的召回率提高。
- 原測試集各類別的 F1 沒有明顯下降。
