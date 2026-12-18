import cv2

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DEFAULT_IMAGE
from src.sam2_segment import SAM2Segmenter, resize_for_display
from src.visualization import show_results


def _standalone_run():

    import argparse

    parser = argparse.ArgumentParser(
        description="SAM2 standalone manual box test"
    )

    parser.add_argument(
        "image",
        nargs="?",
        default=str(DEFAULT_IMAGE)
    )

    args = parser.parse_args()

    image = cv2.imread(args.image)

    if image is None:
        raise ValueError(
            f"無法讀取圖片：{args.image}"
        )

    display = resize_for_display(image)

    sx = image.shape[1] / display.shape[1]
    sy = image.shape[0] / display.shape[0]

    print("請使用滑鼠框選食物")
    print("Enter 或空白鍵：確認選取")
    print("Esc：完成所有框選")

    rois = cv2.selectROIs(
        "Select Food Regions",
        display,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    detections = []

    for x, y, w, h in rois:

        if w <= 0 or h <= 0:
            continue

        detections.append({
            "label": "object",
            "conf": 0.0,
            "bbox": [
                x * sx,
                y * sy,
                (x + w) * sx,
                (y + h) * sy
            ]
        })

    if not detections:
        print("沒有選取任何物件")
        return

    segmenter = SAM2Segmenter()

    items = segmenter.segment_foods(
        image,
        detections,
        resolve_overlap=False
    )

    for item in items:

        print(
            f"#{item['idx']} | "
            f"SAM Score: {item['sam_score']} | "
            f"Area: {item['area_px']} px² | "
            f"Status: {item['status']}"
        )

    show_results(image, items)


if __name__ == "__main__":
    _standalone_run()
