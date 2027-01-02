"""用攝影機拍攝餐前和餐後照片，並直接比較食物面積，可以一組接一組重複執行。

空白鍵：拍照（先餐前、後餐後），看完結果後進入下一組
R：重拍這一組的餐前照片
Q 或 Esc：結束程式

支援 USB 攝影機和樹莓派排線相機。照片和結果存放在 outputs/camera/。
"""

import argparse
import os
import subprocess
import threading
import time
from datetime import datetime
from functools import cache
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # 讓直接執行本檔也能找到專案的其他模組。
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "src.raspberry_pi"

import cv2

from ..config import EXPECTED_NAMES, PROJECT_ROOT
from .compare_meal import compare
from .model_server import request_compare

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "camera"
CAPTURE_SIZE = (1280, 960)
# 對準框占畫面寬和高的比例。餐盤形狀不同時可調整，餐前餐後都會使用同一個框。
FRAME_RATIO = (0.80, 0.85)
# 拍照後短暫忽略按鍵，避免按住空白鍵時連拍兩張。
KEY_DELAY = 1.0
WINDOW = "Bento camera"
RESULT_WINDOW = "Before | After"
QUIT_KEYS = (27, ord("q"), ord("Q"))


class UsbCamera:
    """USB 攝影機。"""

    def __init__(self, index):
        self.capture = cv2.VideoCapture(index, cv2.CAP_V4L2)
        # MJPG 的傳輸量較小，高解析度時畫面才會流暢。
        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_SIZE[0])
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_SIZE[1])
        if not self.capture.isOpened():
            raise RuntimeError(f"無法開啟 USB 攝影機 /dev/video{index}，可能正被其他程式使用。")

    def read(self):
        ok, frame = self.capture.read()
        if not ok:
            raise RuntimeError("讀不到攝影機畫面，請檢查 USB 連接。")
        return frame

    def flush(self):
        """丟掉比較期間留在緩衝區的舊畫面。"""
        for _ in range(6):
            self.capture.grab()

    def close(self):
        self.capture.release()


class CsiCamera:
    """樹莓派排線相機，從 rpicam-vid 讀取連續的 JPEG 畫面。"""

    def __init__(self):
        width, height = map(str, CAPTURE_SIZE)
        self.process = subprocess.Popen(
            ["rpicam-vid", "-t", "0", "-n", "--codec", "mjpeg", "--quality", "95",
             "--framerate", "15", "--width", width, "--height", height, "--flush", "-o", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.latest = None
        self.ready = threading.Condition()
        threading.Thread(target=self._receive, daemon=True).start()

    def _receive(self):
        """持續接收畫面，只保留最新一張，避免畫面越來越慢。"""
        buffer = b""
        while chunk := self.process.stdout.read1(65536):
            buffer += chunk
            # 一張 JPEG 的結尾緊接下一張的開頭，用這個位置切開。
            while (end := buffer.find(b"\xff\xd9\xff\xd8")) >= 0:
                with self.ready:
                    self.latest = buffer[:end + 2]
                    self.ready.notify()
                buffer = buffer[end + 2:]

    def read(self):
        with self.ready:
            if not self.ready.wait_for(lambda: self.latest is not None, timeout=10):
                raise RuntimeError("讀不到相機畫面，請檢查排線，或確認沒有其他程式正在使用相機。")
            data, self.latest = self.latest, None
        import numpy as np

        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("相機畫面損壞，請重新啟動程式。")
        return frame

    def flush(self):
        """丟掉比較期間收到的舊畫面。"""
        with self.ready:
            self.latest = None

    def close(self):
        self.process.terminate()
        self.process.wait()


def open_camera():
    """優先使用 USB 攝影機，沒有時改用排線相機。"""
    devices = Path("/sys/class/video4linux")
    # 樹莓派內建的影像編解碼器也會列在這裡，只挑 USB 裝置。
    for device in sorted(devices.glob("video*"), key=lambda p: int(p.name[5:])):
        # 一台 USB 攝影機可能有多個節點，index 為 0 的才有影像。
        if "/usb" in str(device.resolve()) and (device / "index").read_text().strip() == "0":
            print(f"使用 USB 攝影機 /dev/{device.name}")
            return UsbCamera(int(device.name[5:]))
    try:
        listed = subprocess.run(["rpicam-hello", "--list-cameras"], capture_output=True,
                                text=True, timeout=15)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        listed = None
    if listed and "Available cameras" in listed.stdout + listed.stderr:
        print("使用樹莓派排線相機")
        return CsiCamera()
    raise RuntimeError("找不到攝影機。請接上 USB 攝影機，或關機後接好相機排線再開機。")


def guide_frame(shape):
    """回傳畫面中央對準框的左、上、右、下座標。"""
    h, w = shape[:2]
    box_w, box_h = round(w * FRAME_RATIO[0]), round(h * FRAME_RATIO[1])
    x, y = (w - box_w) // 2, (h - box_h) // 2
    return x, y, x + box_w, y + box_h


def draw_preview(frame, text, color):
    """把框外調暗、畫出對準框，並在上方顯示操作提示。OpenCV 不支援中文，所以用英文。"""
    x, y, right, bottom = guide_frame(frame.shape)
    view = cv2.convertScaleAbs(frame, alpha=0.45)
    view[y:bottom, x:right] = frame[y:bottom, x:right]
    cv2.rectangle(view, (x, y), (right - 1, bottom - 1), color, 3)
    scale = min(1, 1280 / view.shape[1], 800 / view.shape[0])
    view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.rectangle(view, (0, 0), (view.shape[1], 40), (30, 30, 30), -1)
    cv2.putText(view, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return view


def window_closed(name):
    return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1


def take_photo(camera, text, color):
    """顯示即時畫面直到按下按鍵，回傳照片、"retake" 或 None（結束）。"""
    camera.flush()
    started = time.monotonic()
    while True:
        frame = camera.read()
        cv2.imshow(WINDOW, draw_preview(frame, text, color))
        key = cv2.waitKey(1) & 0xff
        if key in QUIT_KEYS or window_closed(WINDOW):
            return None
        if time.monotonic() - started < KEY_DELAY:
            continue
        if key == ord(" "):
            return frame
        if key in (ord("r"), ord("R")):
            return "retake"


@cache
def notify_no_server():
    """整個程式只提示一次。"""
    print("模型服務未啟動，改為自行載入模型，第一組會比較久。", flush=True)


def run_compare(before, after, expected, roi):
    """優先交給模型服務，服務未啟動時自行載入模型。"""
    result = request_compare(before, after, expected, True, roi)
    if result is None:
        notify_no_server()
        result = compare(before, after, expected, True, roi)
    return result


def wait_for_compare(frame, text, *args):
    """在背景比較，同時讓視窗保持回應。回傳比較結果，使用者結束時回傳 None。"""
    outcome = {}

    def work():
        try:
            outcome["result"] = run_compare(*args)
        except Exception as error:
            outcome["error"] = error

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    cv2.imshow(WINDOW, draw_preview(frame, text, (0, 220, 255)))
    while worker.is_alive():
        if cv2.waitKey(100) & 0xff in QUIT_KEYS or window_closed(WINDOW):
            return None
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def show_result(windows):
    """顯示結果，按空白鍵或關閉視窗後繼續。使用者要結束程式時回傳 False。"""
    for title, image in windows.items():
        cv2.imshow(title, image)
    started = time.monotonic()
    while True:
        key = cv2.waitKey(50) & 0xff
        if key in QUIT_KEYS or window_closed(WINDOW):
            return False
        ready = time.monotonic() - started >= KEY_DELAY
        if (key == ord(" ") and ready) or window_closed(RESULT_WINDOW):
            break
    if not window_closed(RESULT_WINDOW):
        cv2.destroyWindow(RESULT_WINDOW)
    return True


def save_photo(path, image):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise RuntimeError(f"無法儲存照片：{path}")


def run(camera, folder, expected):
    """重複拍攝和比較，直到使用者結束。"""
    number = 1
    while True:
        print(f"\n===== 第 {number} 組 =====\n請將餐盤對準框框，按空白鍵拍攝餐前照片。", flush=True)
        before = take_photo(camera, f"Set {number}  BEFORE meal | SPACE: shoot  Q: quit",
                            (70, 220, 70))
        if before is None:
            return
        if isinstance(before, str):
            continue
        before_path = folder / f"set{number}_before.jpg"
        save_photo(before_path, before)

        print("餐前照片已拍攝。請放上餐後的餐盤，按空白鍵拍攝餐後照片（R 重拍餐前）。", flush=True)
        after = take_photo(camera, f"Set {number}  AFTER meal | SPACE: shoot  R: retake before  Q: quit",
                           (60, 160, 255))
        if after is None:
            return
        if isinstance(after, str):
            continue
        after_path = folder / f"set{number}_after.jpg"
        save_photo(after_path, after)

        print("比較中，請稍候…", flush=True)
        try:
            result = wait_for_compare(after, f"Set {number}  Comparing...", before_path, after_path,
                                      expected, guide_frame(after.shape))
        except Exception as error:
            # 一組失敗不影響其他組，留在同一組重拍。
            print(f"比較失敗：{error}\n請重拍這一組。", flush=True)
            continue
        if result is None:
            return
        report, windows = result
        print(report, flush=True)
        (folder / f"set{number}_result.txt").write_text(report, encoding="utf-8")
        for image in windows.values():
            save_photo(folder / f"set{number}_result.jpg", image)
        print("按空白鍵繼續下一組，按 Q 結束。", flush=True)
        if not show_result(windows):
            return
        number += 1


def main():
    """開啟攝影機並重複執行，結束時關閉攝影機和視窗。"""
    parser = argparse.ArgumentParser(description="用攝影機拍攝餐前和餐後照片並比較食物面積。")
    parser.add_argument("--expected", nargs="+", choices=EXPECTED_NAMES, default=EXPECTED_NAMES,
                        help="這個便當應該有的食物類別")
    args = parser.parse_args()
    if not os.environ.get("DISPLAY"):
        parser.error("沒有設定顯示畫面。用 SSH 執行時，請先輸入 export DISPLAY=:0")
    try:
        camera = open_camera()
    except RuntimeError as error:
        parser.error(str(error))

    folder = OUTPUT_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    try:
        run(camera, folder, args.expected)
    except RuntimeError as error:
        raise SystemExit(f"錯誤：{error}") from error
    except KeyboardInterrupt:
        pass
    finally:
        camera.close()
        cv2.destroyAllWindows()
        if any(folder.iterdir()):
            print(f"\n照片和結果已存放在 {folder}")
        else:
            folder.rmdir()


if __name__ == "__main__":
    main()
