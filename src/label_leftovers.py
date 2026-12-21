"""Manually label new training-only meal photos. No predictions are auto-saved."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import cv2

from .config import CLEAN_DATASET_DIR, EXPECTED_NAMES, REFERENCE_DIR, SUPPLEMENT_DIR


def label_photo(image):
    height, width = image.shape[:2]
    scale = min(1, 1200 / width, 720 / height)
    display = cv2.resize(image, (round(width * scale), round(height * scale)))
    h, w = display.shape[:2]
    boxes = []
    title = "Leftovers | 0 staple  1 meat  2 vegetable  3 egg  U undo  S save  E empty  Esc skip"
    while True:
        canvas = display.copy()
        for cls, x, y, bw, bh in boxes:
            cv2.rectangle(canvas, (x, y), (x+bw-1, y+bh-1), (0, 255, 255), 2)
            cv2.putText(canvas, EXPECTED_NAMES[cls], (x, max(18, y-4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.imshow(title, canvas)
        key = cv2.waitKey(60) & 255
        if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            return None
        if ord("0") <= key <= ord("3"):
            x, y, bw, bh = cv2.selectROI(title, canvas, fromCenter=False)
            if bw and bh:
                boxes.append((key-ord("0"), x, y, bw, bh))
        elif key == ord("u") and boxes:
            boxes.pop()
        elif key == ord("e") and not boxes:
            return ""
        elif key == ord("s") and boxes:
            return "".join(f"{cls} {(x+bw/2)/w:.8f} {(y+bh/2)/h:.8f} {bw/w:.8f} {bh/h:.8f}\n"
                           for cls, x, y, bw, bh in boxes)


def save_photo(data, labels, root):
    stem = "leftover_" + hashlib.sha256(data).hexdigest()
    photo = root / "images" / (stem + ".png")
    label = root / "labels" / (stem + ".txt")
    photo.parent.mkdir(parents=True, exist_ok=True)
    label.parent.mkdir(parents=True, exist_ok=True)
    if photo.exists() or label.exists():
        raise FileExistsError(stem)
    with photo.open("xb") as stream:
        stream.write(data)
    try:
        with label.open("x", encoding="ascii") as stream:
            stream.write(labels)
    except Exception:
        photo.unlink()
        raise
    return photo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args()
    # Compare encoded files against existing splits. Related shots still need source grouping.
    by_size = defaultdict(list)
    known = set()
    for root in (CLEAN_DATASET_DIR, REFERENCE_DIR, SUPPLEMENT_DIR):
        for path in root.glob("*/images/*"):
            if path.is_file():
                by_size[path.stat().st_size].append(path)
    print("0 主食 / 1 肉 / 2 蔬菜 / 3 蛋。按數字再拖曳，Enter 確認。"
          "u 復原，s 儲存，e 確認空餐盒，Esc 跳過。")
    try:
        for photo in args.images:
            image = cv2.imread(str(photo))
            if image is None:
                raise ValueError(photo)
            ok, encoded = cv2.imencode(".png", image)
            if not ok:
                raise ValueError(photo)
            for size in (photo.stat().st_size, encoded.nbytes):
                for candidate in by_size.pop(size, []):
                    known.add(hashlib.sha256(candidate.read_bytes()).digest())
            keys = {hashlib.sha256(photo.read_bytes()).digest(), hashlib.sha256(encoded).digest()}
            if keys & known:
                print(f"略過重複圖片：{photo}")
                continue
            print(photo)
            labels = label_photo(image)
            if labels is not None:
                print(save_photo(encoded.tobytes(), labels, SUPPLEMENT_DIR / "train"))
                known.update(keys)
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
