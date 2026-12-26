"""比較同一個便當的餐前和餐後照片，估計每類食物剩下多少。

兩張照片的拍攝距離可能不同，所以不直接比較像素數，而是先除以同一個餐盒的面積：

    剩餘百分比 = (餐後食物面積 / 餐後餐盒面積) / (餐前食物面積 / 餐前餐盒面積) x 100

這個算法的假設：
1. 兩張照片是同一個餐盒，而且框到的是同一道盒緣。
2. 看得到的面積可以代表份量。面積不等於重量，也看不出食物的厚度。
3. 食物和盒緣大致在同一個平面。
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .config import DEFAULT_EXPECTED, EXPECTED_NAMES
from .main import analyze_image
from .sam2_segment import draw_detections_with_area, resize_for_display, summarize_areas
from .tray_roi import find_tray
from .visualization import fit_canvas
from .yolo_detect import set_model

NAMES = dict(zip(EXPECTED_NAMES, ("主食", "肉類", "蔬菜", "蛋")))
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "compare"
MAX_SIDE = 1600       # 拉正後的餐盒長邊上限，避免手機大圖占用太多記憶體
TRAY_MARGIN = 0.05    # 盒緣外多留一點，避免切到超出盒緣的食物
MAX_PERCENT = 110     # 剩餘比例略超過 100% 可能是誤差，超過這個值就要人工確認


def read_image(path):
    """讀取圖片。cv2.imread 在 Windows 讀不到中文路徑，所以先讀成位元組再解碼。"""
    if not Path(path).is_file():
        raise FileNotFoundError(f"找不到圖片：{path}")
    data = np.fromfile(str(path), np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError(f"無法讀取圖片：{path}")
    return image


def order_corners(points):
    """把四個角排成左上、右上、右下、左下，點選順序不影響結果。"""
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    points = points[np.argsort(angles)]
    points = np.roll(points, -int(np.argmin(points.sum(axis=1))), axis=0)
    if not cv2.isContourConvex(points) or cv2.contourArea(points) < 256:
        raise ValueError("餐盒的四個角無法圍成有效的四邊形，請重新指定")
    return points


def rectify_tray(image, corners):
    """把餐盒拉正。回傳拉正後的圖片、餐盒在圖中的範圍，以及餐盒面積。"""
    corners = order_corners(corners)
    top, right, bottom, left = (np.linalg.norm(corners[(i + 1) % 4] - corners[i])
                                for i in range(4))
    width, height = max(top, bottom), max(left, right)
    scale = min(1.0, MAX_SIDE / max(width, height))
    if scale < 1:
        # 先平滑縮小再拉正，避免直接跳著取像素而產生雜點。
        h, w = image.shape[:2]
        size = max(1, round(w * scale)), max(1, round(h * scale))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        corners = corners * np.float32([size[0] / w, size[1] / h])
    width, height = max(1, round(width * scale)), max(1, round(height * scale))
    dx, dy = round(width * TRAY_MARGIN), round(height * TRAY_MARGIN)
    box = (dx, dy, dx + width, dy + height)
    target = np.float32([[dx, dy], [dx + width, dy], [dx + width, dy + height], [dx, dy + height]])
    matrix = cv2.getPerspectiveTransform(corners, target)
    # 超出原圖的留邊用邊緣顏色填滿，避免出現黑邊影響亮度檢查。
    frame = cv2.warpPerspective(image, matrix, (width + 2 * dx, height + 2 * dy),
                                borderMode=cv2.BORDER_REPLICATE)
    return frame, box, width * height


def measure(image, *, corners=None, fixed_camera=False, expected=DEFAULT_EXPECTED):
    """辨識一張照片，回傳各類面積、比例尺和品質報告。"""
    tray = "manual"
    if fixed_camera:
        tray = "fixed"
    elif corners is None:
        corners = find_tray(image, corners=True)
        tray = "auto" if corners is not None else "missing"
    if corners is not None and not fixed_camera:
        frame, box, reference = rectify_tray(image, corners)
    else:
        # 找不到餐盒時仍辨識整張圖，方便檢查，但面積沒有共同的比例尺。
        h, w = image.shape[:2]
        frame, box, reference = image, (0, 0, w, h), h * w
    items, report = analyze_image(frame, roi=None, expected=expected)
    return dict(frame=frame, box=box, tray=tray, reference=reference, items=items,
                report=report, areas=summarize_areas(items), size=image.shape[:2])


def photo_problems(photo, name):
    """列出整張照片不能自動採用的原因。各類食物自己的問題由 compare 逐類說明。"""
    problems = [f"{name}照片{issue}" for issue in photo["report"]["image"]["issues"]]
    if photo["tray"] == "missing":
        problems.append(f"{name}照片找不到餐盒，無法換算拍攝距離。"
                        "請加 --pick 點選四個角，相機沒動過則改用 --fixed-camera")
    return problems


def compare(before, after, eaten=()):
    """比較兩次測量。每類的 usable 為 True 時，百分比才適合直接採用。"""
    problems = photo_problems(before, "餐前") + photo_problems(after, "餐後")
    if not before["items"]:
        problems.append("餐前照片沒有偵測到食物")
    if before["tray"] == after["tray"] == "fixed" and before["size"] != after["size"]:
        problems.append("兩張照片尺寸不同，不符合固定相機的條件")
    comparable = "missing" not in (before["tray"], after["tray"])
    # 沿用 quality.py 的規則：照片中有任何一類要確認，整張的面積都先不採用。
    # 例外是餐後完全沒有食物，這可能是真的吃完，交給下面的 eaten 確認。
    passed = (not problems and before["report"]["auto_areas"] is not None
              and (after["report"]["auto_areas"] is not None or not after["items"]))

    rows = {}
    for label in EXPECTED_NAMES:
        old = before["areas"].get(label, 0) / before["reference"]
        new = after["areas"].get(label, 0) / after["reference"]
        notes = [f"餐前{reason}" for reason in before["report"]["issues"][label]]
        notes += [f"餐後{reason}" for reason in after["report"]["issues"][label]]
        found = label in after["report"]["detected"]
        if not old and not found and not notes:
            continue
        percent = None
        blocked = bool(notes)
        if not old:
            if found:
                notes.append("餐後才出現，餐前可能被蓋住或認錯類別")
            blocked = True
        elif not found:
            # 沒偵測到可能是吃完，也可能是模型漏掉，不能自動當成 0%。
            if label in eaten:
                percent = 0.0
                notes.append("已由使用者確認吃完")
            else:
                notes.append(f"餐後未偵測到，確認吃完請加 --eaten {label}")
                blocked = True
        elif not new:
            # 有偵測到，但遮罩無效或全被其他類別蓋住，不能當成 0%。
            notes.append("餐後有偵測到，但無法取得面積")
            blocked = True
        elif comparable:
            percent = 100 * new / old
            if label in eaten:
                notes.append("餐後仍有偵測到，因此沒有當成吃完")
                blocked = True
            if percent > MAX_PERCENT:
                notes.append("比餐前還多，請檢查餐盒框、辨識類別或食物是否攤開")
                blocked = True
            elif percent > 102:
                notes.append("略高於 100%，可視為幾乎沒吃")
        rows[label] = dict(percent=percent, usable=not blocked, notes=notes,
                           before_tray_percent=100 * old, after_tray_percent=100 * new)
    # 有一類認錯時，少掉的面積常會跑到另一類，所以全部通過才算可以採用。
    passed = passed and bool(rows) and all(row["usable"] for row in rows.values())
    for row in rows.values():
        row["usable"] = passed
    return dict(status="OK" if passed else "REVIEW", problems=problems, foods=rows)


def print_comparison(result):
    """印出每類剩餘比例，以及不能直接採用的原因。"""
    print("\n========== 餐前餐後比較 ==========")
    for problem in result["problems"]:
        print(f"注意：{problem}")
    for label, row in result["foods"].items():
        text = "無法計算" if row["percent"] is None else f"剩下約 {row['percent']:.0f}%"
        if row["percent"] is not None and not row["usable"]:
            text += "（僅供參考）"
        print(f"{NAMES[label]}：{text}")
        for note in row["notes"]:
            print(f"    {note}")
    if result["status"] == "OK":
        print("結果：可以採用。")
    else:
        print("結果：需要人工確認，請對照輸出的圖片。")
    print("數字是看得到的面積比例，不是重量。請確認圖中兩個黃框是同一道盒緣。")


def draw_comparison(before, after, result, height=800):
    """左邊餐前、右邊餐後，標出食物遮罩、黃色餐盒框和剩餘比例。"""
    panels = []
    for photo, title in ((before, "BEFORE"), (after, "AFTER")):
        canvas = draw_detections_with_area(photo["frame"], photo["items"])
        x, y, right, bottom = photo["box"]
        thickness = max(2, round(max(canvas.shape[:2]) / 400))
        if photo["tray"] in ("auto", "manual"):
            cv2.rectangle(canvas, (x, y), (right - 1, bottom - 1), (0, 255, 255), thickness)
        panel = fit_canvas(canvas, 900, height, cv2.INTER_AREA)
        header = np.zeros((50, 900, 3), np.uint8)
        cv2.putText(header, title, (15, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                    (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(np.vstack([header, panel]))
    canvas = np.hstack(panels)
    lines = [f"{label}: " + ("N/A" if row["percent"] is None else f"{row['percent']:.0f}% left")
             for label, row in result["foods"].items()]
    lines.append("status: " + result["status"])
    footer = np.zeros((40 * len(lines) + 20, canvas.shape[1], 3), np.uint8)
    for index, line in enumerate(lines):
        cv2.putText(footer, line, (15, 40 * (index + 1)), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([canvas, footer])


def pick_corners(image, title):
    """讓使用者點選餐盒的四個角。R 重選，Enter 確認，Esc 取消。"""
    shown = resize_for_display(image)
    scale = np.float32([image.shape[1] / shown.shape[1], image.shape[0] / shown.shape[0]])
    points = []

    def click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, click)
    try:
        while True:
            canvas = shown.copy()
            for point in points:
                cv2.circle(canvas, point, 6, (0, 255, 255), -1)
            if len(points) > 1:
                cv2.polylines(canvas, [np.array(points)], len(points) == 4, (0, 255, 255), 2)
            cv2.imshow(title, canvas)
            key = cv2.waitKey(20) & 0xFF
            closed = cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
            if key == 27 or closed:
                raise ValueError("已取消點選餐盒")
            if key in (ord("r"), ord("R")):
                points.clear()
            if key in (10, 13) and len(points) == 4:
                return np.float32(points) * scale
    finally:
        cv2.destroyAllWindows()


def save_comparison(before, after, result, paths, model, output):
    """儲存對照圖和 JSON，方便放進報告或整理成表格。"""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    stem = output / f"{paths[0].stem}__{paths[1].stem}"
    image_path, json_path = Path(f"{stem}.png"), Path(f"{stem}.json")
    cv2.imencode(".png", draw_comparison(before, after, result))[1].tofile(str(image_path))
    data = dict(before=str(paths[0]), after=str(paths[1]), model=str(model),
                tray=[before["tray"], after["tray"]], **result)
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return image_path, json_path


def main():
    """讀取兩張照片，印出剩餘比例並儲存對照圖。"""
    from . import yolo_detect

    parser = argparse.ArgumentParser(description="比較餐前和餐後照片，估計每類食物剩下多少")
    parser.add_argument("before", type=Path, help="餐前照片")
    parser.add_argument("after", type=Path, help="餐後照片")
    parser.add_argument("--model", type=Path, help="YOLO 權重路徑，預設使用 config.py 的 YOLO_MODEL")
    parser.add_argument("--expected", nargs="+", choices=EXPECTED_NAMES, default=DEFAULT_EXPECTED,
                        help="餐前應該有的食物類別")
    parser.add_argument("--eaten", nargs="+", choices=EXPECTED_NAMES, default=(),
                        help="已經看過照片、確認吃完的類別")
    parser.add_argument("--fixed-camera", action="store_true",
                        help="相機完全沒動過，直接比較整張照片")
    parser.add_argument("--pick", action="store_true", help="在兩張照片上點選餐盒的四個角")
    for name in ("before", "after"):
        parser.add_argument(f"--{name}-corners", nargs=8, type=float, metavar="N",
                            help="餐盒四個角的原圖座標 X1 Y1 X2 Y2 X3 Y3 X4 Y4")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR, help="對照圖和 JSON 的資料夾")
    parser.add_argument("--no-gui", action="store_true", help="不開啟結果視窗")
    args = parser.parse_args()
    corners = [args.before_corners, args.after_corners]
    if args.fixed_camera + args.pick + any(corners) > 1:
        parser.error("--fixed-camera、--pick 和四角座標只能選一種")

    paths = (args.before, args.after)
    try:
        if args.model:
            set_model(args.model)
        images = [read_image(path) for path in paths]
        if args.pick:
            corners = [pick_corners(image, title) for image, title in
                       zip(images, ("BEFORE: click 4 corners", "AFTER: click 4 corners"))]
        # 餐後少了某一類很正常，所以只檢查餐前是否缺少預期的食物。
        before = measure(images[0], corners=corners[0], fixed_camera=args.fixed_camera,
                         expected=args.expected)
        after = measure(images[1], corners=corners[1], fixed_camera=args.fixed_camera, expected=())
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    result = compare(before, after, args.eaten)
    print_comparison(result)
    image_path, json_path = save_comparison(before, after, result, paths,
                                            yolo_detect.WEIGHTS_PATH, args.output)
    print(f"對照圖：{image_path}\n數據：{json_path}")
    if not args.no_gui:
        cv2.imshow("Before / After", resize_for_display(cv2.imdecode(
            np.fromfile(str(image_path), np.uint8), cv2.IMREAD_COLOR)))
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
