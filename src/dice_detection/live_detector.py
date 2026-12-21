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
    Generates candidate regions across:
    1. Bright/Dark Top-Face Plane Segmentation (isolates just the top face of a 3D die,
       excluding shaded side faces so 3D angle views don't merge side pips)
    2. MSER (Maximally Stable Extremal Regions)
    3. Multi-threshold Canny + Morphological Closing
    """
    h_img, w_img = small_frame.shape[:2]
    frame_area = h_img * w_img
    min_area = max(180, int(frame_area * 0.0007))
    max_area = int(frame_area * 0.25)

    gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    raw_boxes = []

    # Hypothesis Stream 1: MSER
    try:
        mser = cv2.MSER_create(delta=5, min_area=min_area, max_area=max_area)
        _, mser_boxes = mser.detectRegions(blurred)
        for (x, y, w, h) in mser_boxes:
            if w >= 15 and h >= 15 and 0.62 <= (w / float(h)) <= 1.60:
                raw_boxes.append((int(x), int(y), int(w), int(h)))
    except Exception:
        pass

    # Hypothesis Stream 2: Top-Face Plane Isolation (High-percentile & Otsu thresholds)
    # Isolates the illuminated top face separately from darker shaded side faces of a 3D die
    p80 = float(np.percentile(blurred, 80))
    p88 = float(np.percentile(blurred, 88))
    _, otsu_light = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, high_light = cv2.threshold(blurred, max(120, int((p80 + p88) * 0.5)), 255, cv2.THRESH_BINARY)
    _, otsu_dark = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Hypothesis Stream 3: Canny Edges
    median = np.median(blurred)
    lower = int(max(18, 0.55 * median))
    upper = int(min(220, 1.33 * median))
    if upper <= lower:
        upper = lower + 40
    edges = cv2.Canny(blurred, lower, upper)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    for binary_map in (high_light, otsu_light, closed, otsu_dark):
        contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area or area > max_area:
                continue

            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            if hull_area <= 0 or (area / hull_area) < 0.68:
                continue

            x, y, w, h = cv2.boundingRect(hull)
            if w < 15 or h < 15:
                continue
            # Allow tilted diamond/parallelogram top faces (aspect 0.62 to 1.65)
            if not (0.62 <= (w / float(h)) <= 1.65):
                continue
            if (area / float(w * h)) < 0.45:
                continue

            raw_boxes.append((int(x), int(y), int(w), int(h)))

    return raw_boxes


def detect_dice_in_frame(frame):
    """
    Detects ONLY verified 6-sided dice in `frame` by evaluating both full cube
    proposals and isolated top-face proposals through perspective rectification,
    3x3 canonical grid matching, and the ML DieGateClassifier.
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
        # Test both exact tight top-face crop and 4% padded crop
        for pad_ratio in (0.0, 0.04):
            pad_x = int(round(w * pad_ratio))
            pad_y = int(round(h * pad_ratio))
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(small_frame.shape[1], x + w + pad_x)
            y2 = min(small_frame.shape[0], y + h + pad_y)

            crop = small_frame[y1:y2, x1:x2]
            is_die, _, conf = verify_and_classify_die(crop, min_die_prob=0.58)
            if is_die:
                verified.append((
                    int(x1 / scale),
                    int(y1 / scale),
                    int((x2 - x1) / scale),
                    int((y2 - y1) / scale),
                    conf,
                ))
                break

    merged = non_max_suppression(verified, threshold=0.35)
    merged.sort(key=lambda b: (b[1], b[0]))
    return [(x, y, w, h) for (x, y, w, h, _) in merged]