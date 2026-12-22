import cv2
import numpy as np


def _non_max_suppression(boxes, scores, iou_thresh=0.30):
    if not boxes:
        return []
    b = np.array(boxes, dtype=np.float32)
    s = np.array(scores, dtype=np.float32)
    x1, y1 = b[:, 0], b[:, 1]
    x2, y2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    cx, cy = b[:, 0] + b[:, 2] * 0.5, b[:, 1] + b[:, 3] * 0.5
    areas = b[:, 2] * b[:, 3]

    # Drop any oversized merged super-box that wraps 2+ smaller valid die boxes
    valid_mask = np.ones(len(boxes), dtype=bool)
    for i in range(len(boxes)):
        ix1 = np.maximum(x1[i], x1)
        iy1 = np.maximum(y1[i], y1)
        ix2 = np.minimum(x2[i], x2)
        iy2 = np.minimum(y2[i], y2)
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        child_cov = inter / np.maximum(areas, 1.0)
        contained_children = np.sum((child_cov > 0.72) & (areas < areas[i] * 0.65))
        if contained_children >= 2:
            valid_mask[i] = False

    keep_indices = np.where(valid_mask)[0]
    if keep_indices.size == 0:
        keep_indices = np.arange(len(boxes))

    order = keep_indices[s[keep_indices].argsort()[::-1]]
    keep = []

    while order.size > 0:
        i = int(order[0])
        keep.append(tuple(int(v) for v in boxes[i]))
        rest = order[1:]
        if rest.size == 0:
            break

        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[rest] - inter
        iou = inter / np.maximum(union, 1.0)
        contain = inter / np.maximum(np.minimum(areas[i], areas[rest]), 1.0)

        center_dist = np.hypot(cx[i] - cx[rest], cy[i] - cy[rest])
        min_span = np.minimum(np.maximum(b[i, 2], b[i, 3]), np.maximum(b[rest, 2], b[rest, 3]))
        same_center = center_dist < (0.42 * min_span)

        order = rest[(iou <= iou_thresh) & (contain <= 0.48) & (~same_center)]

    return keep


def detect_dice_in_frame(frame_bgr, max_candidates=60):
    """
    Phase 1 & 2 Multi-Dice Detector:
    Detects white, black, blue, and colored dice via luminance + HSV masks,
    filtering out circular coins, non-square rectangles, background inversions,
    hands, and cup rims.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return []

    fh, fw = frame_bgr.shape[:2]
    frame_area = float(fh * fw)
    min_area = max(400.0, frame_area * 0.0018)
    max_area = frame_area * 0.20

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(blurred)

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    sat_mask = cv2.inRange(hsv, np.array([0, 50, 40]), np.array([180, 255, 255]))
    blue_mask = cv2.inRange(hsv, np.array([88, 45, 38]), np.array([142, 255, 255]))

    _, otsu_light = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, otsu_dark = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    adapt_light = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, -6
    )
    adapt_dark = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 6
    )

    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    raw_masks = [sat_mask, blue_mask, otsu_light, otsu_dark, adapt_light, adapt_dark]
    candidate_boxes = []
    candidate_scores = []

    for m in raw_masks:
        if float(np.mean(m > 0)) > 0.60:
            continue

        cleaned = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_open)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_close)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (min_area <= area <= max_area):
                continue

            hull = cv2.convexHull(cnt)
            hull_area = max(cv2.contourArea(hull), 1.0)
            solidity = area / hull_area
            if solidity < 0.86:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            if w < 22 or h < 22:
                continue

            aspect = w / float(max(h, 1))
            if not (0.68 <= aspect <= 1.48):
                continue

            roi_gray = gray[y : y + h, x : x + w]
            if roi_gray.size == 0 or float(np.std(roi_gray)) < 16.0:
                continue

            if x <= 1 and y <= 1 and (w >= fw * 0.90 or h >= fh * 0.90):
                continue

            pad_x = max(2, int(w * 0.05))
            pad_y = max(2, int(h * 0.05))
            bx = max(0, x - pad_x)
            by = max(0, y - pad_y)
            bw = min(fw - bx, w + 2 * pad_x)
            bh = min(fh - by, h + 2 * pad_y)

            squareness = 1.0 - abs(1.0 - min(aspect, 1.0 / aspect))
            score = 0.55 * solidity + 0.45 * squareness
            candidate_boxes.append((bx, by, bw, bh))
            candidate_scores.append(score)

    merged = _non_max_suppression(candidate_boxes, candidate_scores, iou_thresh=0.30)
    return merged[:max_candidates]