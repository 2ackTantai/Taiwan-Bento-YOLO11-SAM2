"""樹莓派本機模型服務。執行 python src/raspberry_pi/model_server.py，按 Ctrl+C 停止。"""

import base64
import errno
import json
import os
import socket
import struct
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # 讓直接執行本檔也能找到專案的其他模組。
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "src.raspberry_pi"

# Linux 抽象 Unix socket 隨程序結束自動釋放，不開網路連接埠。
ADDRESS = f"\0bento-{os.getuid()}-{Path(__file__).parent.resolve().stat().st_ino}"


def check_user(conn):
    credentials = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
    if struct.unpack("iII", credentials)[1] != os.getuid():
        raise PermissionError("模型服務僅限同一使用者")


def request_image(path, gui, montage):
    """只有服務未啟動時回傳 None，避免推論錯誤時又載入第二份模型。"""
    with socket.socket(socket.AF_UNIX) as conn:
        conn.settimeout(180)
        try:
            conn.connect(ADDRESS)
        except ConnectionRefusedError:
            return None
        check_user(conn)
        request = dict(path=str(path.resolve()), gui=gui, montage=montage)
        conn.sendall(json.dumps(request).encode() + b"\n")
        with conn.makefile("rb") as stream:
            response = json.load(stream)
    if "error" in response:
        raise RuntimeError(response["error"])

    windows = {}
    if response["windows"]:
        import cv2
        import numpy as np

        for title, data in response["windows"].items():
            buf = np.frombuffer(base64.b64decode(data), dtype=np.uint8)
            windows[title] = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return response["report"], windows


def handle(conn, analyze):
    import cv2

    with conn.makefile("rb") as stream:
        request = json.loads(stream.readline(65536))
    report, windows = analyze(Path(request["path"]), request["gui"], request["montage"])
    # 僅傳送顯示用縮圖，不傳送完整遮罩或模型物件。
    frames = {}
    for title, frame in windows.items():
        ok, data = cv2.imencode(".png", frame)
        if not ok:
            raise ValueError("無法編碼結果圖片")
        frames[title] = base64.b64encode(data).decode("ascii")
    return dict(report=report, windows=frames)


def serve():
    with socket.socket(socket.AF_UNIX) as listener:
        try:
            listener.bind(ADDRESS)
        except OSError as error:
            if error.errno == errno.EADDRINUSE:
                raise SystemExit("模型服務已在執行。") from error
            raise
        listener.listen(4)
        print("正在載入 YOLO NCNN 和 SAM2…", flush=True)
        import numpy as np
        from .main import analyze, get_segmenter
        from .yolo_detect import IMGSZ, detect_foods

        detect_foods(np.zeros((IMGSZ, IMGSZ, 3), dtype=np.uint8))
        get_segmenter().predictor.setup_model()
        print("模型已就緒，可在另一個終端機執行 python src/raspberry_pi/main.py。按 Ctrl+C 停止服務。",
              flush=True)
        while True:
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(15)
                try:
                    check_user(conn)
                    try:
                        response = handle(conn, analyze)
                    except Exception as error:
                        response = {"error": str(error)}
                    conn.sendall(json.dumps(response).encode())
                except OSError:
                    # 用戶端中途關閉時，繼續等待下一次請求。
                    continue


if __name__ == "__main__":
    try:
        serve()
    except KeyboardInterrupt:
        print("\n模型服務已停止。")
