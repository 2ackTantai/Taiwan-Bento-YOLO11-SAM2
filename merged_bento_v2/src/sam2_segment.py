"""SAM2 分割模組：可獨立框選測試，也可由 main 匯入。"""
from pathlib import Path
import cv2
import numpy as np
import torch
from ultralytics.models.sam import SAM2Predictor

DEFAULT_IMAGE = Path(__file__).resolve().parent.parent / 'img.png'
MODEL_PATH = '../weights/sam2.1_t.pt'
SAM_CONF = 0.05
MIN_AREA = 20


def resize_for_display(image, max_w=1280, max_h=800, interp=cv2.INTER_AREA):
    h, w = image.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    return cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=interp) if scale < 1 else image.copy()


def clip_bbox(bbox, shape):
    h, w = shape[:2]
    x1, y1, x2, y2 = bbox
    return (max(0, min(w, int(np.floor(x1)))), max(0, min(h, int(np.floor(y1)))),
            max(0, min(w, int(np.ceil(x2)))), max(0, min(h, int(np.ceil(y2)))))


class SAM2Segmenter:
    def __init__(self, model_path=MODEL_PATH, device=None):
        self.device = device if device is not None else (0 if torch.cuda.is_available() else 'cpu')
        self.predictor = SAM2Predictor(overrides=dict(model=str(model_path), task='segment', mode='predict', imgsz=1024, conf=SAM_CONF, device=self.device, save=False, verbose=False))

    def segment_foods(self, image, detections, resolve_overlap=True):
        """輸入 BGR 原圖及 YOLO detections；每個框獨立提示，共用影像特徵。"""
        if not detections:
            return []
        h, w = image.shape[:2]
        items = []
        self.predictor.reset_image()
        try:
            self.predictor.set_image(image)
            for idx, det in enumerate(detections, 1):
                x1, y1, x2, y2 = clip_bbox(det['bbox'], image.shape)
                mask = np.zeros((h, w), np.uint8)
                score = None
                status = 'no_mask'
                if x2 > x1 and y2 > y1:
                    result = self.predictor(bboxes=[[x1, y1, x2, y2]])[0]
                    if result.masks is not None and len(result.masks.data):
                        data = result.masks.data.detach().cpu().numpy()
                        scores = result.boxes.conf.detach().cpu().numpy() if result.boxes is not None else None
                        k = int(np.argmax(scores)) if scores is not None and len(scores) == len(data) else 0
                        score = float(scores[k]) if scores is not None and len(scores) == len(data) else None
                        if data[k].shape != (h, w):
                            raise RuntimeError(f'SAM mask shape {data[k].shape} != original {(h,w)}; check Ultralytics version.')
                        mask = (data[k] > 0.5).astype(np.uint8) * 255
                        # 限制在提示框內，避免分割蔓延到其他格；不內縮。
                        mask[:y1] = 0
                        mask[y2:] = 0
                        mask[:, :x1] = 0
                        mask[:, x2:] = 0
                        if cv2.countNonZero(mask) < MIN_AREA:
                            mask.fill(0)
                            status = 'too_small'
                        else:
                            status = 'ok'
                else:
                    status = 'invalid_bbox'
                items.append({**det, 'idx': idx, 'coords': (x1,y1,x2,y2), 'sam_score': score,
                              'status': status, 'raw_mask': mask, 'raw_area_px': cv2.countNonZero(mask)})
        finally:
            self.predictor.reset_image()
        return finalize_masks(image, items, resolve_overlap)


def finalize_masks(image, items, resolve_overlap=True):
    """所有候選遮罩先生成，再分配重疊像素。飯類最後，其他按 SAM 品質分數。"""
    claimed = np.zeros(image.shape[:2], np.uint8)
    ordered = sorted(items, key=lambda i: (i['label'] == 'rice_staple', -(i['sam_score'] if i['sam_score'] is not None else -1), -i['conf'], i['idx']))
    for item in ordered:
        raw = item['raw_mask']
        mask = cv2.bitwise_and(raw, cv2.bitwise_not(claimed)) if resolve_overlap else raw.copy()
        claimed = cv2.bitwise_or(claimed, mask)
        x1,y1,x2,y2 = item['coords']
        area = cv2.countNonZero(mask)
        box_area = max(0,x2-x1)*max(0,y2-y1)
        item.update(mask=mask, area_px=area, box_area_px=box_area,
                    ratio=100*area/box_area if box_area else 0.,
                    overlap_removed_px=item['raw_area_px']-area,
                    roi=image[y1:y2,x1:x2].copy(), binary=mask[y1:y2,x1:x2].copy())
        if item['status'] == 'ok' and area == 0:
            item['status'] = 'fully_overlapped'
    return sorted(items, key=lambda i:i['idx'])


def summarize_areas(items):
    masks = {}
    for item in items:
        label = item['label']
        masks[label] = cv2.bitwise_or(masks[label], item['mask']) if label in masks else item['mask'].copy()
    return {label: cv2.countNonZero(mask) for label, mask in masks.items()}


COLORS = {'rice_staple':(230,180,60), 'meat':(30,100,250), 'egg':(0,220,255), 'vegetable':(70,220,70)}


def draw_detections_with_area(image, items):
    canvas = image.copy()
    for item in items:
        color = COLORS.get(item['label'], (220,100,220))
        fg = item['mask'] > 0
        canvas[fg] = (0.6*canvas[fg] + 0.4*np.array(color)).astype(np.uint8)
        contours, _ = cv2.findContours(item['mask'].copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, color, 2)
        x1,y1,x2,y2 = item['coords']
        if x2 <= x1 or y2 <= y1:
            continue
        cv2.rectangle(canvas,(x1,y1),(x2-1,y2-1),color,1)
        text = f"#{item['idx']} {item['label']} {item['conf']:.2f} | {item['area_px']}px"
        cv2.putText(canvas,text,(x1,max(20,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,0.5,color,2,cv2.LINE_AA)
    return canvas


def _fit(img, w, h, interp):
    canvas = np.zeros((h,w,3),np.uint8)
    ih,iw = img.shape[:2]
    s = min(w/iw,h/ih)
    nw,nh = max(1,round(iw*s)),max(1,round(ih*s))
    x,y = (w-nw)//2,(h-nh)//2