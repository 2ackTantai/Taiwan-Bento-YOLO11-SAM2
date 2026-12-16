"""便當辨識主程式。依序讀圖、偵測食物、分割並顯示面積。"""

import argparse
from pathlib import Path

import cv2

from sam2_segment import SAM2Segmenter
from visualization import print_results, show_results
from yolo_detect import detect_foods


# 從 main.py 往上兩層找到專案目錄，從其他資料夾啟動也能找到預設圖片。
PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_IMAGE_PATH = str(PROJECT_DIR / "img" / "test2.jpg")

RESOLVE_OVERLAP = True          # 同一個像素只分給一個食物，避免重複計算面積
SHOW_ROI_BINARY_WINDOWS = True  # 額外顯示每個食物的彩色裁切圖與黑白遮罩


def get_image_path() -> Path:
    """優先使用命令列指定的圖片。未指定時用預設路徑，預設也留空才詢問。"""
    parser = argparse.ArgumentParser()
    # nargs="?" 表示圖片路徑可省略，例如可直接執行 python main.py。
    parser.add_argument("image", nargs="?")
    args = parser.parse_args()

    path = args.image or DEFAULT_IMAGE_PATH.strip() or input("請輸入圖片路徑：")
    # 貼上檔案路徑時可能帶有引號，只移除外層引號與首尾空白。
    return Path(path.strip().strip('"').strip("'"))


def main():
    # 1. 分別檢查檔案是否存在，以及 OpenCV 能否將內容解碼成圖片。
    img_path = get_image_path()
    if not img_path.is_file():
        raise FileNotFoundError(f"找不到圖片：{img_path}")

    image = cv2.imread(str(img_path))
    if image is None:
        raise ValueError(f"無法讀取圖片：{img_path}")

    # 2. YOLO 讀取圖片路徑，每個偵測結果包含食物類別、信心度和矩形框。
    detections = detect_foods(img_path)
    print(f"圖片：{img_path.name}")
    print(f"偵測到 {len(detections)} 個目標")

    # 沒有框就只顯示原圖，直接結束，省去載入 SAM2 的時間。
    if not detections:
        print("未偵測到食物")
        show_results(image, [], show_montage=False)
        return

    # 3. SAM2 在原圖上依照各個框分割食物，將遮罩和像素面積加入結果。
    segmenter = SAM2Segmenter()
    items = segmenter.segment_foods(image, detections, resolve_overlap=RESOLVE_OVERLAP)

    # 4. 統計與分割使用同一個重疊設定，讓報表知道能否加總各類面積。
    print_results(items, resolve_overlap=RESOLVE_OVERLAP)
    show_results(image, items, show_montage=SHOW_ROI_BINARY_WINDOWS)


# 直接執行本檔才啟動辨識，其他程式匯入時不會自動開啟視窗。
if __name__ == "__main__":
    main()