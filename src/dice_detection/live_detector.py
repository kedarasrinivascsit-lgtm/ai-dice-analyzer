import cv2
import numpy as np
import time
from pathlib import Path


DEBUG_DIR = Path(__file__).resolve().parents[2] / "results" / "live_detector_debug"

DEBUG_ENABLED = True
DEBUG_INTERVAL = 2.0

_last_debug_time = 0.0


def non_max_suppression(detections, threshold=0.45):

    if not detections:
        return []

    detections = sorted(
        detections,
        key=lambda box: box[2] * box[3],
        reverse=True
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

            intersection = (
                max(0, ix2 - ix1) *
                max(0, iy2 - iy1)
            )

            union = (
                w1 * h1 +
                w2 * h2 -
                intersection
            )

            iou = intersection / max(union, 1)

            if iou < threshold:
                remaining.append(box)

        detections = remaining

    return selected


def detect_pip_centers(mask, min_area, max_area):

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    centers = []
    diagnostics = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if not min_area <= area <= max_area:
            continue

        perimeter = cv2.arcLength(
            contour,
            True
        )

        if perimeter <= 0:
            continue

        circularity = (
            4.0 * np.pi * area /
            (perimeter * perimeter)
        )

        x, y, w, h = cv2.boundingRect(contour)

        ratio = w / float(max(h, 1))

        diagnostics.append({
            "area": round(area, 1),
            "circularity": round(circularity, 3),
            "width": w,
            "height": h,
            "ratio": round(ratio, 3)
        })

        if circularity < 0.50:
            continue

        if not 0.55 <= ratio <= 1.80:
            continue

        centers.append((
            x + w / 2.0,
            y + h / 2.0
        ))

    return centers, diagnostics


def filter_interior_pips(mask, min_area, max_area):

    h_m, w_m = mask.shape[:2]
    margin = max(2, int(min(w_m, h_m) * 0.04))

    interior = mask.copy()
    interior[:margin, :] = 0
    interior[-margin:, :] = 0
    interior[:, :margin] = 0
    interior[:, -margin:] = 0

    return detect_pip_centers(
        interior,
        min_area,
        max_area
    )


def remove_duplicate_pips(centers, minimum_distance=5):

    unique = []

    for center in centers:

        duplicate = False

        for existing in unique:

            distance = np.hypot(
                center[0] - existing[0],
                center[1] - existing[1]
            )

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

    if width < 20 or height < 20:
        return False, {}

    gray = cv2.cvtColor(
        candidate,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    candidate_area = width * height

    min_pip_area = max(
        25,
        candidate_area * 0.0005
    )

    max_pip_area = candidate_area * 0.025

    _, otsu = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    block_size = min(
        31,
        min(width, height) // 2 * 2 - 1
    )

    block_size = max(11, block_size)

    adaptive = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        7
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    otsu_clean = cv2.morphologyEx(
        otsu,
        cv2.MORPH_OPEN,
        kernel
    )

    adaptive_clean = cv2.morphologyEx(
        adaptive,
        cv2.MORPH_OPEN,
        kernel
    )

    otsu_centers, otsu_details = filter_interior_pips(
        otsu_clean,
        min_pip_area,
        max_pip_area
    )

    adaptive_centers, adaptive_details = filter_interior_pips(
        adaptive_clean,
        min_pip_area,
        max_pip_area
    )

    all_centers = remove_duplicate_pips(
        otsu_centers + adaptive_centers,
        minimum_distance=max(
            4,
            min(width, height) * 0.025
        )
    )

    strong_adaptive = [
        d for d in adaptive_details
        if d["circularity"] >= 0.70 and 0.65 <= d["ratio"] <= 1.50
    ]

    valid_pip_evidence = (
        len(otsu_centers) >= 1
        or len(strong_adaptive) >= 2
        or (len(strong_adaptive) == 1 and strong_adaptive[0]["circularity"] >= 0.78)
    )

    diagnostics = {
        "otsu_count": len(otsu_centers),
        "adaptive_count": len(adaptive_centers),
        "strong_adaptive_count": len(strong_adaptive),
        "unique_count": len(all_centers),
        "otsu_details": otsu_details,
        "adaptive_details": adaptive_details
    }

    return valid_pip_evidence, diagnostics


def detect_dice_in_frame(frame):

    global _last_debug_time

    if frame is None or frame.size == 0:
        return []

    height, width = frame.shape[:2]

    scale = min(1.0, 640.0 / width)

    if scale < 1.0:

        small_frame = cv2.resize(
            frame,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA
        )

    else:
        small_frame = frame.copy()

    gray = cv2.cvtColor(
        small_frame,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    median = np.median(blurred)

    lower = int(max(25, 0.66 * median))
    upper = int(min(220, 1.33 * median))

    if upper <= lower:
        upper = lower + 50

    edges = cv2.Canny(
        blurred,
        lower,
        upper
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (5, 5)
    )

    closed = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        closed,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    detections = []
    candidate_reports = []

    frame_area = (
        small_frame.shape[0] *
        small_frame.shape[1]
    )

    min_area = frame_area * 0.004
    max_area = frame_area * 0.25

    candidate_index = 0

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < min_area or area > max_area:
            continue

        hull = cv2.convexHull(contour)

        hull_area = cv2.contourArea(hull)

        if hull_area <= 0:
            continue

        solidity = area / hull_area

        if solidity < 0.65:
            continue

        x, y, w, h = cv2.boundingRect(hull)

        if w < 20 or h < 20:
            continue

        ratio = w / float(h)

        if not 0.50 <= ratio <= 2.0:
            continue

        rectangularity = area / float(w * h)

        if rectangularity < 0.35:
            continue

        padding_x = max(2, int(w * 0.04))
        padding_y = max(2, int(h * 0.04))

        x1 = max(0, x - padding_x)
        y1 = max(0, y - padding_y)

        x2 = min(
            small_frame.shape[1],
            x + w + padding_x
        )

        y2 = min(
            small_frame.shape[0],
            y + h + padding_y
        )

        candidate_crop = small_frame[y1:y2, x1:x2]

        passed, pip_info = inspect_pip_evidence(
            candidate_crop
        )

        candidate_index += 1

        candidate_reports.append({
            "index": candidate_index,
            "bbox": (x1, y1, x2 - x1, y2 - y1),
            "area": round(area, 1),
            "solidity": round(solidity, 3),
            "ratio": round(ratio, 3),
            "passed": passed,
            "pip_info": pip_info
        })

        if passed:

            original_x = int(x1 / scale)
            original_y = int(y1 / scale)

            original_w = int((x2 - x1) / scale)
            original_h = int((y2 - y1) / scale)

            detections.append((
                original_x,
                original_y,
                original_w,
                original_h
            ))

    detections = non_max_suppression(
        detections,
        threshold=0.45
    )

    detections.sort(
        key=lambda box: (
            box[1],
            box[0]
        )
    )

    current_time = time.perf_counter()

    if DEBUG_ENABLED and (
        current_time - _last_debug_time >= DEBUG_INTERVAL
    ):

        _last_debug_time = current_time

        if candidate_reports:

            DEBUG_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            print("\n========== LIVE DETECTION DIAGNOSTICS ==========")

            for report in candidate_reports:

                print(
                    f"\nCandidate {report['index']}: "
                    f"BBox={report['bbox']}"
                )

                print(
                    f"Area={report['area']} | "
                    f"Solidity={report['solidity']} | "
                    f"Ratio={report['ratio']}"
                )

                info = report["pip_info"]

                print(
                    f"Otsu pips={info.get('otsu_count', 0)} | "
                    f"Adaptive pips={info.get('adaptive_count', 0)} | "
                    f"Strong adaptive={info.get('strong_adaptive_count', 0)} | "
                    f"Unique pips={info.get('unique_count', 0)}"
                )

                print(
                    "Otsu contour details:",
                    info.get("otsu_details", [])
                )

                print(
                    "Adaptive contour details:",
                    info.get("adaptive_details", [])
                )

                print(
                    "DECISION:",
                    "ACCEPTED" if report["passed"] else "REJECTED"
                )

                crop_x, crop_y, crop_w, crop_h = report["bbox"]

                debug_crop = small_frame[
                    crop_y:crop_y + crop_h,
                    crop_x:crop_x + crop_w
                ]

                cv2.imwrite(
                    str(
                        DEBUG_DIR /
                        f"candidate_{report['index']}.jpg"
                    ),
                    debug_crop
                )

            print("\nFinal detections:", len(detections))
            print("===============================================\n")

        else:
            print("\nNo candidates passed the geometric filters.")

    return detections