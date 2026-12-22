import cv2
import numpy as np


def _non_max_suppression(boxes, scores, iou_thresh=0.28):
    if not boxes:
        return []
    b = np.array(boxes, dtype=np.float32)
    s = np.array(scores, dtype=np.float32)
    x1, y1 = b[:, 0], b[:, 1]
    x2, y2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    cx, cy = b[:, 0] + b[:, 2] * 0.5, b[:, 1] + b[:, 3] * 0.5
    areas = b[:, 2] * b[:, 3]

    # Reject container/tray boxes that enclose 2 or more smaller die candidates
    valid_mask = np.ones(len(boxes), dtype=bool)
    for i in range(len(boxes)):
        ix1 = np.maximum(x1[i], x1)
        iy1 = np.maximum(y1[i], y1)
        ix2 = np.minimum(x2[i], x2)
        iy2 = np.minimum(y2[i], y2)
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        child_cov = inter / np.maximum(areas, 1.0)
        if np.sum((child_cov > 0.65) & (areas < areas[i] * 0.65)) >= 2:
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
        max_span = np.maximum(np.maximum(b[i, 2], b[i, 3]), np.maximum(b[rest, 2], b[rest, 3]))
        same_center = center_dist < (0.48 * max_span)

        order = rest[(iou <= iou_thresh) & (contain <= 0.48) & (~same_center)]

    return keep


def _perceptual_lab_gradient_mask(frame_bgr):
    """
    Computes color-agnostic boundary mask across CIE L*a*b* channels so dice of ANY
    color (white, blue, black, red, translucent, wood) separate cleanly from any surface.
    """
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    grad_total = np.zeros_like(l_ch, dtype=np.float32)
    for ch in (l_ch, a_ch, b_ch):
        blur = cv2.GaussianBlur(ch, (5, 5), 0)
        gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
        grad_total += cv2.magnitude(gx, gy)

    grad_norm = cv2.normalize(grad_total, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, edge_bin = cv2.threshold(grad_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edge_bin, cv2.MORPH_CLOSE, k_close, iterations=2)

    # Fill closed die interiors
    h, w = closed.shape
    flood = closed.copy()
    mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, mask, (0, 0), 255)
    interiors = cv2.bitwise_not(flood)
    return cv2.bitwise_or(closed, interiors)


def detect_dice_in_frame(frame_bgr, max_candidates=40):
    """
    Universal Multi-Dice Detector for any die color, surface, and mobile camera angle.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return []

    fh, fw = frame_bgr.shape[:2]
    frame_area = float(fh * fw)
    min_area = max(300.0, frame_area * 0.0012)
    max_area = frame_area * 0.18

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8)).apply(blurred)

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    _, a_ch, b_ch = cv2.split(lab)
    chroma = cv2.sqrt(
        (a_ch.astype(np.float32) - 128.0) ** 2 + (b_ch.astype(np.float32) - 128.0) ** 2
    )
    chroma_u8 = np.clip(chroma * 2.0, 0, 255).astype(np.uint8)
    _, chroma_mask = cv2.threshold(chroma_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # Captures colored dice (blue, red, green, yellow, etc.) even inside dark containers
    hsv_color_mask = cv2.inRange(hsv, (0, 55, 55), (179, 255, 255))

    lab_grad_mask = _perceptual_lab_gradient_mask(frame_bgr)
    adapt_light = cv2.adaptiveThreshold(
        clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, -6
    )
    adapt_dark = cv2.adaptiveThreshold(
        clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 6
    )
    _, otsu_light = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, otsu_dark = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    raw_masks = [
        lab_grad_mask,
        chroma_mask,
        hsv_color_mask,
        adapt_light,
        adapt_dark,
        otsu_light,
        otsu_dark,
    ]
    candidate_boxes = []
    candidate_scores = []

    for m in raw_masks:
        if float(np.mean(m > 0)) > 0.56:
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
            if solidity < 0.80:
                continue

            (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
            if rw < 18 or rh < 18:
                continue
            rot_aspect = rw / float(max(rh, 1.0))
            if not (0.58 <= rot_aspect <= 1.72):
                continue
            rectangularity = area / max(float(rw * rh), 1.0)
            if rectangularity < 0.72:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            if x <= 1 and y <= 1 and (w >= fw * 0.85 or h >= fh * 0.85):
                continue

            roi_gray = gray[y : y + h, x : x + w]
            if roi_gray.size == 0 or float(np.std(roi_gray)) < 13.0:
                continue

            pad_x = max(3, int(w * 0.06))
            pad_y = max(3, int(h * 0.06))
            bx = max(0, x - pad_x)
            by = max(0, y - pad_y)
            bw = min(fw - bx, w + 2 * pad_x)
            bh = min(fh - by, h + 2 * pad_y)

            rot_squareness = 1.0 - abs(1.0 - min(rot_aspect, 1.0 / rot_aspect))
            score = 0.40 * solidity + 0.35 * rectangularity + 0.25 * rot_squareness
            candidate_boxes.append((bx, by, bw, bh))
            candidate_scores.append(score)

    merged = _non_max_suppression(candidate_boxes, candidate_scores, iou_thresh=0.30)
    return merged[:max_candidates]


detect_dice = detect_dice_in_frame