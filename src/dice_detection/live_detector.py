import cv2
import numpy as np
import time
from pathlib import Path


DEBUG_DIR = Path(__file__).resolve().parents[2] / "results" / "live_detector_debug"
DEBUG_ENABLED = False
DEBUG_INTERVAL = 2.0
_last_debug_time = 0.0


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
    diagnostics = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if not min_area <= area <= max_area:
            continue

        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue

        circularity = 4.0 * np.pi * area / (perimeter * perimeter)
        x, y, w, h = cv2.boundingRect(contour)
        ratio = w / float(max(h, 1))

        diagnostics.append({
            "area": round(area, 1),
            "circularity": round(circularity, 3),
            "width": w,
            "height": h,
            "ratio": round(ratio, 3),
        })

        if circularity < 0.52:
            continue

        if not 0.55 <= ratio <= 1.85:
            continue

        centers.append((x + w / 2.0, y + h / 2.0))

    return centers, diagnostics


def filter_interior_pips(mask, min_area, max_area):
    h_m, w_m = mask.shape[:2]
    margin = max(2, int(min(w_m, h_m) * 0.05))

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
    if width < 22 or height < 22:
        return False, {}

    gray = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY)

    # Check surface uniformity: a die face has a dominant clean background color
    p80 = float(np.percentile(gray, 80))
    uniform_ratio = float(np.mean(np.abs(gray.astype(np.float32) - p80) <= 38.0))
    if uniform_ratio < 0.48:
        return False, {"reason": "non_uniform_surface"}

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    candidate_area = width * height
    min_pip_area = max(16, candidate_area * 0.0012)
    max_pip_area = candidate_area * 0.032

    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    block_size = min(31, (min(width, height) // 2) * 2 - 1)
    block_size = max(11, block_size)
    adaptive = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        7,
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    otsu_clean = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel)
    adaptive_clean = cv2.morphologyEx(adaptive, cv2.MORPH_OPEN, kernel)

    otsu_centers, otsu_details = filter_interior_pips(otsu_clean, min_pip_area, max_pip_area)
    adaptive_centers, adaptive_details = filter_interior_pips(adaptive_clean, min_pip_area, max_pip_area)

    all_centers = remove_duplicate_pips(
        otsu_centers + adaptive_centers,
        minimum_distance=max(4, min(width, height) * 0.03),
    )

    # Reject textured rectangles/text blocks with > 14 speckles (max visible on 3 faces of a d6 is 15)
    if len(all_centers) > 15 or len(otsu_centers) > 14:
        return False, {"reason": "too_many_blobs", "unique_count": len(all_centers)}

    strong_adaptive = [
        d for d in adaptive_details
        if d["circularity"] >= 0.68 and 0.62 <= d["ratio"] <= 1.55
    ]

    valid_pip_evidence = (
        (1 <= len(otsu_centers) <= 14)
        or (2 <= len(strong_adaptive) <= 12)
        or (len(strong_adaptive) == 1 and strong_adaptive[0]["circularity"] >= 0.76)
    )

    diagnostics = {
        "otsu_count": len(otsu_centers),
        "adaptive_count": len(adaptive_centers),
        "strong_adaptive_count": len(strong_adaptive),
        "unique_count": len(all_centers),
        "otsu_details": otsu_details,
        "adaptive_details": adaptive_details,
    }

    return valid_pip_evidence, diagnostics


def detect_dice_in_frame(frame):
    global _last_debug_time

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
    lower = int(max(25, 0.66 * median))
    upper = int(min(220, 1.33 * median))
    if upper <= lower:
        upper = lower + 50

    edges = cv2.Canny(blurred, lower, upper)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections = []
    candidate_reports = []
    frame_area = small_frame.shape[0] * small_frame.shape[1]
    min_area = frame_area * 0.0035
    max_area = frame_area * 0.18

    for idx, contour in enumerate(contours, start=1):
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area <= 0:
            continue

        solidity = area / hull_area
        if solidity < 0.72:
            continue

        x, y, w, h = cv2.boundingRect(hull)
        if w < 22 or h < 22:
            continue

        # Tight square/cuboid bounding box ratio (rejects elongated books/phones/rulers)
        ratio = w / float(h)
        if not 0.68 <= ratio <= 1.48:
            continue

        rectangularity = area / float(w * h)
        if rectangularity < 0.48:
            continue

        padding_x = max(2, int(w * 0.03))
        padding_y = max(2, int(h * 0.03))
        x1 = max(0, x - padding_x)
        y1 = max(0, y - padding_y)
        x2 = min(small_frame.shape[1], x + w + padding_x)
        y2 = min(small_frame.shape[0], y + h + padding_y)

        candidate_crop = small_frame[y1:y2, x1:x2]
        passed, pip_info = inspect_pip_evidence(candidate_crop)

        candidate_reports.append({
            "index": idx,
            "bbox": (x1, y1, x2 - x1, y2 - y1),
            "passed": passed,
            "pip_info": pip_info,
        })

        if passed:
            detections.append((
                int(x1 / scale),
                int(y1 / scale),
                int((x2 - x1) / scale),
                int((y2 - y1) / scale),
            ))

    detections = non_max_suppression(detections, threshold=0.45)
    detections.sort(key=lambda box: (box[1], box[0]))

    current_time = time.perf_counter()
    if DEBUG_ENABLED and (current_time - _last_debug_time >= DEBUG_INTERVAL) and candidate_reports:
        _last_debug_time = current_time
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        for report in candidate_reports:
            cx, cy, cw, ch = report["bbox"]
            cv2.imwrite(
                str(DEBUG_DIR / f"candidate_{report['index']}.jpg"),
                small_frame[cy : cy + ch, cx : cx + cw],
            )

    return detections