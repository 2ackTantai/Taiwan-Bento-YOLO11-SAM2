"""檢查照片和辨識結果，決定這張照片的食物面積能否用來比較。"""

import cv2
import numpy as np

from .config import (BRIGHTNESS_RANGE, CLASS_THRESHOLDS, EXPECTED_NAMES,
                     MAX_BORDERLINE_DETECTIONS, MAX_CROSS_OVERLAP, MIN_SAM_SCORE,
                     MIN_SHARPNESS, REVIEW_CONF_MARGIN, WARN_CROSS_OVERLAP)
from .sam2_segment import summarize_areas


def image_quality(frame):
    """檢查畫面是否太亮、太暗或模糊，並保留測量值。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = min(1, 640 / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    brightness = float(gray.mean())
    # 用相鄰像素的亮度變化估計清晰度。失焦時，邊緣通常比較不明顯。
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    issues = []
    low, high = BRIGHTNESS_RANGE
    if brightness < low or brightness > high:
        issues.append("過暗" if brightness < low else "過亮")
    if sharpness < MIN_SHARPNESS:
        issues.append("可能失焦")
    return dict(brightness=brightness, sharpness=sharpness, issues=issues)


def check_quality(frame, items, tray_status, expected=EXPECTED_NAMES):
    """找出食物之間的重疊，再決定能否使用去重後的面積。"""
    image = image_quality(frame)
    issues = {label: [] for label in EXPECTED_NAMES}
    warnings = {label: [] for label in EXPECTED_NAMES}
    present = {item["label"] for item in items}
    # 缺少預期的食物可能是漏判，不能直接當成已經吃完。
    for label in expected:
        if label not in present:
            issues[label].append("未偵測到，請確認是否有此食物")

    # 先按類別記錄每個像素被幾個遮罩圈到。同一點可能同時有同類和跨類重疊。
    by_class = {}
    borderline = []
    for index, item in enumerate(items, 1):
        label = item["label"]
        if label not in by_class:
            by_class[label] = np.zeros_like(item["raw_mask"], dtype=np.uint16)
        by_class[label] += item["raw_mask"] > 0
        if CLASS_THRESHOLDS[label] <= item["conf"] < CLASS_THRESHOLDS[label] + REVIEW_CONF_MARGIN:
            # 這個框通過了偵測門檻，但分數很接近下限，先記下來。
            borderline.append(index)
    coverage = sum(by_class.values())
    overlaps = []
    same_class = []
    cross_class = []
    for index, item in enumerate(items, 1):
        label = item["label"]
        reasons = issues[label]
        tag = f"#{item.get('idx', index)} "
        area = item["raw_area_px"]
        mask = item["raw_mask"] > 0
        own = by_class[label]
        # own > 1：同一類圈到兩次以上。coverage > own：還有其他類食物也圈到這個像素。
        same, cross, overlap = (np.count_nonzero(mask & shared) / area if area else 0
                                for shared in (own > 1, coverage > own, coverage > 1))
        overlaps.append(overlap)
        same_class.append(same)
        cross_class.append(cross)
        if same:
            warnings[label].append(tag + f"同類重疊 {same:.1%}，面積已去重")
        # 重疊分給別類食物後，這份食物少掉的比例。少掉太多代表框或類別可能有錯。
        lost = np.count_nonzero(mask & (coverage > own) & (item["mask"] == 0)) / area if area else 0
        if lost > MAX_CROSS_OVERLAP:
            reasons.append(tag + f"跨類重疊 {cross:.1%}，其中 {lost:.1%} 已分給其他食物")
        elif cross >= WARN_CROSS_OVERLAP:
            warnings[label].append(tag + f"跨類重疊 {cross:.1%}")
        # 同類食物完全重複時，其中一個框去重後會剩 0 像素，這是正常情況。
        duplicate = item["status"] == "fully_overlapped" and same == 1
        if not duplicate and (item["status"] != "ok" or not item["area_px"] or not area):
            reasons.append(tag + f"遮罩無效 ({item['status']})")
        if item["conf"] < CLASS_THRESHOLDS[label]:
            reasons.append(tag + f"偵測信心度偏低 ({item['conf']:.2f})")
        elif index in borderline:
            target = reasons if len(borderline) > MAX_BORDERLINE_DETECTIONS else warnings[label]
            target.append(tag + f"偵測信心度接近門檻 ({item['conf']:.2f})")
        if item["sam_score"] is None or item["sam_score"] < MIN_SAM_SCORE:
            reasons.append(tag + "分割分數偏低或缺失")

    # 只要有一項需要人工確認，就優先顯示 REVIEW。只有警告時仍可使用面積。
    review = (not items or image["issues"] or tray_status not in ("auto", "manual")
              or any(issues.values()))
    status = "WARNING" if any(warnings.values()) else "PASS"
    # PASS 和 WARNING 都會回傳各類面積。REVIEW 仍保留檢查結果，但不提供自動計算用的面積。
    return dict(status="REVIEW" if review else status, image=image, tray=tray_status,
                warnings=warnings, same_class_overlap=same_class, cross_class_overlap=cross_class,
                issues=issues, detected=sorted(present), overlap_fractions=overlaps,
                auto_areas=None if review else summarize_areas(items))


def print_quality(report):
    """逐類列出警告和需要人工檢查的原因，編號對應畫面中的食物框。"""
    tray = {"auto": "正常", "manual": "手動指定", "missing": "找不到可靠外框",
            "cut_off": "食物貼到邊緣，可能沒有完整入鏡",
            "disabled": "已停用，需確認範圍"}
    print("\n========== 辨識品質分析 ==========")
    print("圖片品質：" + ("、".join(report["image"]["issues"]) or "正常"))
    print("餐盒定位：" + tray[report["tray"]])
    print("\n食物類別       辨識狀態")
    print("-" * 40)
    for label, reasons in report["issues"].items():
        status = "正常" if label in report["detected"] else "未指定且未偵測到"
        if reasons:
            status = "需要確認：" + "、".join(reasons)
        elif report["warnings"][label]:
            status = "警告：" + "、".join(report["warnings"][label])
        print(f"{label:<15}{status}")
    print("-" * 40)
    print(f"整體狀態：{report['status']}")
    if report["image"]["issues"]:
        print("建議：請調整光線與對焦後重新拍攝。")
    if report["tray"] in ("missing", "cut_off", "disabled"):
        print("建議：請確認餐盒位置或手動指定 ROI。")
    names = dict(zip(EXPECTED_NAMES, ["白飯或主食", "肉類", "蔬菜", "蛋類"]))
    flagged = [names[label] for label, reasons in report["issues"].items() if reasons]
    if flagged:
        print("建議：請確認" + "、".join(flagged) + "的辨識與分割範圍。")
    if report["status"] == "REVIEW":
        print("暫不進行自動剩食計算。")
    elif report["status"] == "WARNING":
        print("已保留各類食物面積，可繼續進行剩食分析。")
