"""Check one photo before releasing areas for automatic meal comparisons."""

import cv2
import numpy as np

from .config import (BRIGHTNESS_RANGE, CLASS_THRESHOLDS, EXPECTED_NAMES,
                     MAX_BORDERLINE_DETECTIONS, MAX_CROSS_OVERLAP, MIN_SAM_SCORE,
                     MIN_SHARPNESS, REVIEW_CONF_MARGIN, WARN_CROSS_OVERLAP)
from .sam2_segment import summarize_areas


def image_quality(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    scale = min(1, 640 / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    brightness = float(gray.mean())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    issues = []
    low, high = BRIGHTNESS_RANGE
    if brightness < low or brightness > high:
        issues.append("過暗" if brightness < low else "過亮")
    if sharpness < MIN_SHARPNESS:
        issues.append("可能失焦")
    return dict(brightness=brightness, sharpness=sharpness, issues=issues)


def check_quality(frame, items, tray_status, expected=EXPECTED_NAMES):
    """Use masks before overlap removal so the allocation order cannot hide conflicts."""
    image = image_quality(frame)
    issues = {label: [] for label in EXPECTED_NAMES}
    warnings = {label: [] for label in EXPECTED_NAMES}
    present = {item["label"] for item in items}
    for label in expected:
        if label not in present:
            issues[label].append("未偵測到，請確認是否有此食物")

    # Count every raw pixel once per mask. A pixel may have both kinds of overlap.
    by_class = {}
    borderline = []
    for index, item in enumerate(items, 1):
        label = item["label"]
        if label not in by_class:
            by_class[label] = np.zeros_like(item["raw_mask"], dtype=np.uint16)
        by_class[label] += item["raw_mask"] > 0
        if CLASS_THRESHOLDS[label] <= item["conf"] < CLASS_THRESHOLDS[label] + REVIEW_CONF_MARGIN:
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
        same = np.count_nonzero(mask & (own > 1)) / area if area else 0
        cross = np.count_nonzero(mask & (coverage > own)) / area if area else 0
        overlaps.append(np.count_nonzero(mask & (coverage > 1)) / area if area else 0)
        same_class.append(same)
        cross_class.append(cross)
        if same:
            warnings[label].append(tag + f"同類重疊 {same:.1%}，面積已去重")
        if cross >= WARN_CROSS_OVERLAP:
            target = reasons if cross > MAX_CROSS_OVERLAP else warnings[label]
            target.append(tag + f"跨類重疊 {cross:.1%}")
        duplicate = item["status"] == "fully_overlapped" and same == 1 and area > 0
        if not duplicate and (item["status"] != "ok" or not item["area_px"] or not area):
            reasons.append(tag + f"遮罩無效 ({item['status']})")
        if item["conf"] < CLASS_THRESHOLDS[label]:
            reasons.append(tag + f"偵測信心度偏低 ({item['conf']:.2f})")
        elif index in borderline:
            target = reasons if len(borderline) > MAX_BORDERLINE_DETECTIONS else warnings[label]
            target.append(tag + f"偵測信心度接近門檻 ({item['conf']:.2f})")
        if item["sam_score"] is None or item["sam_score"] < MIN_SAM_SCORE:
            reasons.append(tag + "分割分數偏低或缺失")

    review = (not items or image["issues"] or tray_status not in ("auto", "manual")
              or any(issues.values()))
    status = "WARNING" if any(warnings.values()) else "PASS"
    return dict(status="REVIEW" if review else status, image=image, tray=tray_status,
                warnings=warnings, same_class_overlap=same_class, cross_class_overlap=cross_class,
                issues=issues, detected=sorted(present), overlap_fractions=overlaps,
                auto_areas=None if review else summarize_areas(items))


def print_quality(report):
    tray = {"auto": "正常", "manual": "手動指定", "missing": "找不到可靠外框",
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
    if report["tray"] in ("missing", "disabled"):
        print("建議：請確認餐盒位置或手動指定 ROI。")
    names = dict(zip(EXPECTED_NAMES, ["白飯或主食", "肉類", "蔬菜", "蛋類"]))
    flagged = [names[label] for label, reasons in report["issues"].items() if reasons]
    if flagged:
        print("建議：請確認" + "、".join(flagged) + "的辨識與分割範圍。")
    if report["status"] == "REVIEW":
        print("暫不進行自動剩食計算。")
    elif report["status"] == "WARNING":
        print("已保留各類食物面積，可繼續進行剩食分析。")
