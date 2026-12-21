import cv2
import numpy as np


def non_max_suppression(detections, threshold=0.45):
    if not detections:
        return []

    detections = sorted(
        detections,
        key=lambda box: box[2] * box[3],
        reverse=True,
    )

    selected = []
    while detections:
        current = detections.pop(0)
        selected.append(current)
        x1, y1, w1, h1 = current
        remaining = []

        for box in detections:
            x2, y2, w2, h2 = box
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


def detect_pip_centers(mask, min_area, max_area):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    centers = []
    areas = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if not min_area <= area <= max_area:
            continue

        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue

        circularity = 4.0 * np.pi * area / (perimeter * perimeter)
        if circularity < 0.62:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        ratio = w / float(max(h, 1))
        if not 0.55 <= ratio <= 1.85:
            continue

        centers.append((x + w / 2.0, y + h / 2.0))
        areas.append(area)

    if len(areas) >= 2 and (max(areas) / max(min(areas), 1.0)) > 2.8:
        return []

    return centers


def filter_interior_pips(mask, min_area, max_area):
    h_m, w_m = mask.shape[:2]
    margin = max(2, int(min(w_m, h_m) * 0.08))

    interior = mask.copy()
    interior[:margin, :] = 0
    interior[-margin:, :] = 0
    interior[:, :margin] = 0
    interior[:, -margin:] = 0

    return detect_pip_centers(interior, min_area, max_area)


def remove_duplicate_pips(centers, minimum_distance=5):
    unique = []
    for center in centers:
        duplicate = False
        for existing in unique:
            distance = np.hypot(center[0] - existing[0], center[1] - existing[1])
            if distance < minimum_distance:
                duplicate = True
                break
        if not duplicate:
            unique.append(center)
    return unique


def inspect_pip_evidence(candidate):
    if candidate is None or candidate.size == 0:
        return False, {}

    height, width = candidate.shape[:2]
    if width < 24 or height < 24:
        return False, {}

    gray = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY)

    # Require clean, uniform die surface (>= 60%)
    p75 = float(np.percentile(gray, 75))
    p25 = float(np.percentile(gray, 25))
    p50 = float(np.percentile(gray, 50))
    body_tone = p75 if abs(p75 - p50) <= abs(p25 - p50) else p25
    uniform_ratio = float(np.mean(np.abs(gray.astype(np.float32) - body_tone) <= 30.0))
    if uniform_ratio < 0.60:
        return False, {"reason": "non_uniform_surface"}

    contrast_span = float(np.percentile(gray, 92) - np.percentile(gray, 8))
    if contrast_span < 38.0:
        return False, {"reason": "low_contrast"}

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    candidate_area = width * height
    min_pip_area = max(8.0, candidate_area * 0.0018)
    max_pip_area = candidate_area * 0.040

    _, otsu_dark = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, otsu_light = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    otsu_dark_clean = cv2.morphologyEx(otsu_dark, cv2.MORPH_OPEN, kernel)
    otsu_light_clean = cv2.morphologyEx(otsu_light, cv2.MORPH_OPEN, kernel)

    dark_centers = filter_interior_pips(otsu_dark_clean, min_pip_area, max_pip_area)
    light_centers = filter_interior_pips(otsu_light_clean, min_pip_area, max_pip_area)

    best_otsu = dark_centers if len(dark_centers) >= len(light_centers) else light_centers
    unique_pips = remove_duplicate_pips(
        best_otsu,
        minimum_distance=max(4.5, min(width, height) * 0.035),
    )

    if not (1 <= len(unique_pips) <= 12):
        return False, {"reason": "invalid_pip_count", "count": len(unique_pips)}

    return True, {"unique_count": len(unique_pips)}


def detect_dice_in_frame(frame):
    if frame is None or frame.size == 0:
        return []

    height, width = frame.shape[:2]
    scale = min(1.0, 640.0 / width)

    if scale < 1.0:
        small_frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        small_frame = frame.copy()

    gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    median = np.median(blurred)
    lower = int(max(28, 0.68 * median))
    upper = int(min(220, 1.35 * median))
    if upper <= lower:
        upper = lower + 45

    edges = cv2.Canny(blurred, lower, upper)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections = []
    frame_area = small_frame.shape[0] * small_frame.shape[1]
    min_area = frame_area * 0.003
    max_area = frame_area * 0.15

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area <= 0:
            continue

        solidity = area / hull_area
        if solidity < 0.80:
            continue

        x, y, w, h = cv2.boundingRect(hull)
        if w < 24 or h < 24:
            continue

        ratio = w / float(h)
        if not 0.75 <= ratio <= 1.34:
            continue

        rectangularity = area / float(w * h)
        if rectangularity < 0.58:
            continue

        # Verify the object stands out from its surrounding surface (not a flat wall/skin patch)
        pad = max(4, int(w * 0.15))
        sx1, sy1 = max(0, x - pad), max(0, y - pad)
        sx2, sy2 = min(small_frame.shape[1], x + w + pad), min(small_frame.shape[0], y + h + pad)
        outer_patch = gray[sy1:sy2, sx1:sx2]
        inner_patch = gray[y : y + h, x : x + w]
        if outer_patch.size > inner_patch.size and inner_patch.size > 0:
            inner_mean = float(np.mean(inner_patch))
            outer_sum = float(np.sum(outer_patch)) - float(np.sum(inner_patch))
            outer_cnt = max(1, outer_patch.size - inner_patch.size)
            ring_mean = outer_sum / outer_cnt
            if abs(inner_mean - ring_mean) < 18.0:
                continue

        inset_x = max(1, int(w * 0.02))
        inset_y = max(1, int(h * 0.02))
        x1 = max(0, x + inset_x)
        y1 = max(0, y + inset_y)
        x2 = min(small_frame.shape[1], x + w - inset_x)
        y2 = min(small_frame.shape[0], y + h - inset_y)

        candidate_crop = small_frame[y1:y2, x1:x2]
        passed, _ = inspect_pip_evidence(candidate_crop)

        if passed:
            detections.append((
                int(x1 / scale),
                int(y1 / scale),
                int((x2 - x1) / scale),
                int((y2 - y1) / scale),
            ))

    detections = non_max_suppression(detections, threshold=0.45)
    detections.sort(key=lambda box: (box[1], box[0]))
    return detections