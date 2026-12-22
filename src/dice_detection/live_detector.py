import cv2
import numpy as np


def _non_max_suppression(boxes, scores, iou_thresh=0.42):
    if not boxes:
        return []
    b = np.array(boxes, dtype=np.float32)
    s = np.array(scores, dtype=np.float32)
    x1, y1 = b[:, 0], b[:, 1]
    x2, y2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    areas = b[:, 2] * b[:, 3]
    order = s.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(tuple(int(v) for v in boxes[i]))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        union = areas[i] + areas[order[1:]] - inter
        iou = inter / np.maximum(union, 1.0)
        order = order[1:][iou <= iou_thresh]
    return keep


def _split_touching_box(x, y, w, h):
    """Splits 2:1 touching adjacent dice into two square sub-proposals."""
    ratio = w / float(max(h, 1))
    if 1.72 <= ratio <= 2.45:
        half_w = w // 2
        return [(x, y, half_w, h), (x + half_w, y, w - half_w, h)]
    if 0.41 <= ratio <= 0.58:
        half_h = h // 2
        return [(x, y, w, half_h), (x, y + half_h, w, h - half_h)]
    return [(x, y, w, h)]


def detect_dice_in_frame(frame_bgr, max_candidates=60):
    """
    Phase 1 & 2 Multi-Dice Detector:
    Combines luminance adaptive thresholding, CLAHE Otsu, and HSV chromatic
    segmentation (blue, red, green, yellow, dark/white dice) with morphological
    shadow detachment so all visible dice get tight bounding boxes simultaneously.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return []

    fh, fw = frame_bgr.shape[:2]
    frame_area = float(fh * fw)
    min_area = max(320.0, frame_area * 0.0014)
    max_area = frame_area * 0.24

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(blurred)

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # Colored dice mask (captures blue, cyan, red, green, yellow dice cleanly)
    sat_mask = cv2.inRange(hsv, np.array([0, 48, 38]), np.array([180, 255, 255]))
    # Specific blue/indigo dice boost (common in test sessions)
    blue_mask = cv2.inRange(hsv, np.array([88, 42, 35]), np.array([142, 255, 255]))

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
            # Reject irregular hands, fingers, and curved cup rims
            if solidity < 0.76:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            if w < 18 or h < 18:
                continue

            for sx, sy, sw, sh in _split_touching_box(x, y, w, h):
                aspect = sw / float(max(sh, 1))
                if not (0.55 <= aspect <= 1.82):
                    continue
                if sw * sh < min_area or sw * sh > max_area:
                    continue

                pad_x = max(2, int(sw * 0.06))
                pad_y = max(2, int(sh * 0.06))
                bx = max(0, sx - pad_x)
                by = max(0, sy - pad_y)
                bw = min(fw - bx, sw + 2 * pad_x)
                bh = min(fh - by, sh + 2 * pad_y)

                squareness = 1.0 - abs(1.0 - min(aspect, 1.0 / aspect))
                score = 0.55 * solidity + 0.45 * squareness
                candidate_boxes.append((bx, by, bw, bh))
                candidate_scores.append(score)

    merged = _non_max_suppression(candidate_boxes, candidate_scores, iou_thresh=0.45)
    return merged[:max_candidates]