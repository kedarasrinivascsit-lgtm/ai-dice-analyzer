import cv2
import numpy as np
from .die_classifier import verify_and_classify_die


def non_max_suppression(detections, threshold=0.35):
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


def _extract_contours_from_map(binary_map, min_area, max_area, raw_boxes):
    contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area <= 0:
            continue

        solidity = area / hull_area
        x, y, w, h = cv2.boundingRect(hull)
        if w < 14 or h < 14:
            continue

        aspect = w / float(h)

        # If two dice touch side-by-side (aspect ~1.7-2.6 or lower solidity), split them
        if (1.68 <= aspect <= 2.75 or (solidity < 0.72 and area > min_area * 2.2)):
            roi = binary_map[y : y + h, x : x + w]
            eroded = cv2.erode(roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
            sub_cnts, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if len(sub_cnts) >= 2:
                for sc in sub_cnts:
                    if cv2.contourArea(sc) < min_area * 0.55:
                        continue
                    sx, sy, sw, sh = cv2.boundingRect(sc)
                    if sw >= 13 and sh >= 13 and 0.62 <= (sw / float(sh)) <= 1.62:
                        raw_boxes.append((int(x + sx), int(y + sy), int(sw), int(sh), 0.85))
                continue

        if solidity < 0.68:
            continue
        if not (0.62 <= aspect <= 1.62):
            continue

        rectangularity = area / float(w * h)
        if rectangularity < 0.45:
            continue

        # Score candidate by squareness and solidity so small dice rank ahead of large clutter
        square_score = 1.0 - min(abs(1.0 - aspect), 0.6)
        geom_priority = 0.55 * solidity + 0.45 * square_score
        raw_boxes.append((int(x), int(y), int(w), int(h), float(geom_priority)))


def _generate_candidate_boxes(small_frame):
    """
    Generates multi-die candidate bounding boxes across:
    1. CLAHE-equalized adaptive light/dark segmentation (handles uneven lighting across 8-12+ dice)
    2. Color saturation & LAB b* channels (isolates blue/colored dice on light/wood surfaces)
    3. Multi-scale Canny edge contours
    """
    h_img, w_img = small_frame.shape[:2]
    frame_area = h_img * w_img
    min_area = max(150, int(frame_area * 0.00055))
    max_area = int(frame_area * 0.25)

    gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
    blurred = cv2.GaussianBlur(clahe, (5, 5), 0)

    hsv = cv2.cvtColor(small_frame, cv2.COLOR_BGR2HSV)
    sat_blurred = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)

    lab = cv2.cvtColor(small_frame, cv2.COLOR_BGR2LAB)
    b_channel = cv2.GaussianBlur(lab[:, :, 2], (5, 5), 0)

    raw_boxes = []
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    # 1. Color & Blue-Channel Segmentation
    _, sat_mask = cv2.threshold(sat_blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    sat_mask = cv2.morphologyEx(sat_mask, cv2.MORPH_CLOSE, close_kernel)
    _, blue_mask = cv2.threshold(b_channel, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, close_kernel)

    # 2. Local Adaptive Light & Dark Segmentation (supports 8-12+ dice across shadows)
    adapt_light = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 45, -7
    )
    adapt_dark = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 45, 7
    )

    # 3. Global Otsu Light & Dark
    _, otsu_light = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, otsu_dark = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 4. Canny Edge Contours
    median = np.median(blurred)
    lower = int(max(18, 0.55 * median))
    upper = int(min(220, 1.33 * median))
    if upper <= lower:
        upper = lower + 40
    edges = cv2.Canny(blurred, lower, upper)
    closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

    for binary_map in (sat_mask, blue_mask, adapt_light, adapt_dark, otsu_light, otsu_dark, closed_edges):
        _extract_contours_from_map(binary_map, min_area, max_area, raw_boxes)

    # Deduplicate overlapping proposals while preserving up to 60 distinct multi-die candidates
    deduped = []
    for (x, y, w, h, prio) in sorted(raw_boxes, key=lambda b: b[4], reverse=True):
        is_dup = False
        for (ux, uy, uw, uh, _) in deduped:
            ix1, iy1 = max(x, ux), max(y, uy)
            ix2, iy2 = min(x + w, ux + uw), min(y + h, uy + uh)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            union = w * h + uw * uh - inter
            if (inter / max(union, 1)) > 0.70:
                is_dup = True
                break
        if not is_dup:
            deduped.append((x, y, w, h, prio))
        if len(deduped) >= 60:
            break

    return [(x, y, w, h) for (x, y, w, h, _) in deduped]


def detect_dice_in_frame(frame):
    """
    Detects all visible 6-sided dice simultaneously in `frame` without capping
    at a single die, rejecting background objects via 3x3 canonical d6 + ML gate.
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
        for pad_ratio in (0.0, 0.05):
            pad_x = int(round(w * pad_ratio))
            pad_y = int(round(h * pad_ratio))
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(small_frame.shape[1], x + w + pad_x)
            y2 = min(small_frame.shape[0], y + h + pad_y)

            crop = small_frame[y1:y2, x1:x2]
            is_die, _, conf = verify_and_classify_die(crop, min_die_prob=0.52)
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
    merged.sort(key=lambda b: (b[1] // 30, b[0]))
    return [(x, y, w, h) for (x, y, w, h, _) in merged]