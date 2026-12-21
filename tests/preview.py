"""測試檔共用的 OpenCV 預覽視窗。"""

import argparse
import sys
import unittest

import cv2

from src.config import DEFAULT_IMAGE


def launch(demo, *, sam=False):
    if "--unit" in sys.argv:
        unittest.main(argv=[arg for arg in sys.argv if arg != "--unit"], verbosity=2)
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit", action="store_true", help="只執行單元測試")
    parser.add_argument("--demo", action="store_true", help="開啟預覽（預設）")
    parser.add_argument("image", nargs="?", default=str(DEFAULT_IMAGE))
    parser.add_argument("--no-gui", action="store_true")
    if sam:
        parser.add_argument("--bbox", type=int, nargs=4, action="append",
                            metavar=("X1", "Y1", "X2", "Y2"))
    args = parser.parse_args()
    if sam and args.no_gui and not args.bbox:
        parser.error("--no-gui 需要提供 --bbox X1 Y1 X2 Y2")
    image = cv2.imread(args.image)
    if image is None:
        parser.error(f"無法讀取圖片：{args.image}")
    demo(image, args)


def preview(title, sliders, render, no_gui, *, reselect=False):
    """參數變更時才重新計算。按 R 回傳 True，供 SAM2 重新選框。"""
    defaults = [value for _, value, _ in sliders]
    if no_gui:
        render(*defaults)
        return False
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    try:
        for name, value, limit in sliders:
            cv2.createTrackbar(name, title, value, limit, lambda _: None)
        previous = None
        while True:
            values = [cv2.getTrackbarPos(name, title) for name, _, _ in sliders]
            if values != previous:
                frame = render(*values)
                cv2.imshow(title, frame)
                previous = values
            key = cv2.waitKey(40) & 0xff
            if key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return False
            if key == ord("r") and reselect:
                return True
    finally:
        cv2.destroyAllWindows()
