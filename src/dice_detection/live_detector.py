import cv2
import numpy as np
from .die_classifier import verify_and_classify_die


def non_max_suppression(detections, threshold=0.40):
    if not detections:
        return []

    detections = sorted(
        detections,
        key=lambda item: item[4],
        reverse=True,
    )

    selected = []
    while detections:
        current = detections.pop(0)
        selected.append(current)
        x1, y1, w1, h1, _ = current
        remaining = []

        for box in detections:
            x2, y2, w2, h2, _ = box
            ix1 = max(x1, x2)
            iy1 = max(y1, y2)
            ix2 = min(x1 + w1, x2 + w2)
            iy2 = min(y1 + h1, y2 + h2)

            intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            union = w1 * h1 + w2 * h2 - intersection
            iou = intersection / max(union, 1)

            if iou < threshold:
                remaining.append(box)

        detections = remaining

    return selected


def _generate_candidate_boxes(small_frame):
    """
    Generates multi-scale candidate cube regions across MSER, Canny edges,
    and adaptive Otsu light/dark regions so dice at normal camera distances
    (16-180 px) are reliably proposed.
    """
    h_img, w_img = small_frame.shape[:2]
    frame_area = h_img * w_img
    min_area = max(220, int(frame_area * 0.0009))
    max_area = int(frame_area * 0.22)

    gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    raw_boxes = []

    # Hypothesis Stream 1: MSER
    try:
        mser = cv2.MSER_create(delta=5, min_area=min_area, max_area=max_area)
        _, mser_boxes = mser.detectRegions(blurred)
        for (x, y, w, h) in mser_boxes:
            if w >= 16 and h >= 16 and 0.68 <= (w / float(h)) <= 1.45:
                raw_boxes.append((int(x), int(y), int(w), int(h)))
    except Exception:
        pass

    # Hypothesis Stream 2: Canny + Morphological Closing
    median = np.median(blurred)
    lower = int(max(20, 0.58 * median))
    upper = int(min(220, 1.33 * median))
    if upper <= lower:
        upper = lower + 40

    edges = cv2.Canny(blurred, lower, upper)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    # Hypothesis Stream 3: Bright/Dark Solid Body Segmentation
    _, bright_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright_mask = cv2.morphologyEx(bright_mask, cv2.MORPH_OPEN, kernel)

    for binary_map in (closed, bright_mask):
        contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area or area > max_area:
                continue

            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if hull_area <= 0 or (area / hull_area) < 0.72:
                continue

            x, y, w, h = cv2.boundingRect(hull)
            if w < 16 or h < 16:
                continue
            if not (0.68 <= (w / float(h)) <= 1.45):
                continue
            if (area / float(w * h)) < 0.50:
                continue

            raw_boxes.append((int(x), int(y), int(w), int(h)))

    return raw_boxes


def detect_dice_in_frame(frame):
    """
    Detects ONLY verified 6-sided dice in `frame` by passing multi-modal
    region proposals through perspective rectification, 3x3 canonical grid
    matching, and the ML DieGateClassifier.
    """
    if frame is None or frame.size == 0:
        return []

    height, width = frame.shape[:2]
    scale = min(1.0, 640.0 / width)
    small_frame = (
        cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else frame.copy()
    )

    raw_boxes = _generate_candidate_boxes(small_frame)
    verified = []

    for (x, y, w, h) in raw_boxes:
        pad_x = max(1, int(w * 0.03))
        pad_y = max(1, int(h * 0.03))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(small_frame.shape[1], x + w + pad_x)
        y2 = min(small_frame.shape[0], y + h + pad_y)

        crop = small_frame[y1:y2, x1:x2]
        is_die, _, conf = verify_and_classify_die(crop, min_die_prob=0.62)
        if is_die:
            verified.append((
                int(x1 / scale),
                int(y1 / scale),
                int((x2 - x1) / scale),
                int((y2 - y1) / scale),
                conf,
            ))

    merged = non_max_suppression(verified, threshold=0.40)
    merged.sort(key=lambda b: (b[1], b[0]))
    return [(x, y, w, h) for (x, y, w, h, _) in merged]