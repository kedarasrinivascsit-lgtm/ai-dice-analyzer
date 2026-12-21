import cv2
import numpy as np


WARP_SIZE = 240
VERBOSE_DIAGNOSTICS = False


def _log(*args):
    if VERBOSE_DIAGNOSTICS:
        print(*args)


def empty_result(status="UNCERTAIN"):
    return {
        "face": None,
        "dots": 0,
        "confidence": 0.0,
        "status": status,
    }


def prepare_image(image):
    if image is None or image.size == 0:
        return None

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if image.ndim != 3 or image.shape[2] != 3:
        return None

    h, w = image.shape[:2]
    if h < 24 or w < 24:
        return None

    interp = cv2.INTER_CUBIC if max(h, w) < WARP_SIZE else cv2.INTER_AREA
    return cv2.resize(image, (WARP_SIZE, WARP_SIZE), interpolation=interp)


def verify_die_surface(gray):
    """
    Ensures the crop actually has a clean, uniform die-face surface
    (rejects patterned objects, text, fingers, and background clutter).
    """
    margin = int(WARP_SIZE * 0.10)
    core = gray[margin : WARP_SIZE - margin, margin : WARP_SIZE - margin]
    if core.size == 0:
        return False

    # Dominant surface tone (75th percentile for light dice, 25th for dark dice)
    p75 = float(np.percentile(core, 75))
    p25 = float(np.percentile(core, 25))
    p50 = float(np.percentile(core, 50))

    # Pick whichever tone represents the flat die body (closer to median)
    body_tone = p75 if abs(p75 - p50) <= abs(p25 - p50) else p25
    uniform_ratio = float(np.mean(np.abs(core.astype(np.float32) - body_tone) <= 32.0))

    # At least 58% of the die face must be flat, uniform die material
    return uniform_ratio >= 0.58


def create_threshold_masks(gray):
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    masks = []

    # Method 1: Adaptive Gaussian (uneven lighting/shadows)
    adaptive = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        8,
    )
    masks.append(adaptive)

    # Method 2: Global Otsu
    _, otsu = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )
    masks.append(otsu)

    # Method 3: CLAHE + Adaptive (low-contrast pips on bright top faces)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blurred)
    clahe_adaptive = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        10,
    )
    masks.append(clahe_adaptive)

    return masks


def extract_pips(mask, gray=None):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    pips = []
    margin = int(WARP_SIZE * 0.06)
    center_xy = WARP_SIZE / 2.0
    max_corner_radius = WARP_SIZE * 0.58  # Excludes dark background outside rounded die corners

    for contour in contours:
        area = cv2.contourArea(contour)
        if not 28 <= area <= 820:
            continue

        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue

        circularity = 4.0 * np.pi * area / (perimeter * perimeter)
        if circularity < 0.60:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if w < 5 or h < 5:
            continue

        ratio = w / float(h)
        if not 0.48 <= ratio <= 2.30:
            continue

        if (
            x < margin
            or y < margin
            or x + w > WARP_SIZE - margin
            or y + h > WARP_SIZE - margin
        ):
            continue

        cx = x + w / 2.0
        cy = y + h / 2.0

        # Reject corner artifacts outside the rounded square of the die
        if np.hypot(cx - center_xy, cy - center_xy) > max_corner_radius:
            continue

        local_brightness = 128.0
        pip_darkness = 60.0
        if gray is not None:
            rx1 = max(0, x - 6)
            ry1 = max(0, y - 6)
            rx2 = min(WARP_SIZE, x + w + 6)
            ry2 = min(WARP_SIZE, y + h + 6)
            patch = gray[ry1:ry2, rx1:rx2]
            pip_patch = gray[y : y + h, x : x + w]
            if patch.size > 0 and pip_patch.size > 0:
                local_brightness = float(np.percentile(patch, 80))
                pip_darkness = float(np.percentile(pip_patch, 25))

        # Require real contrast between the pip center and its surrounding face surface
        if (local_brightness - pip_darkness) < 28.0:
            continue

        pips.append({
            "x": cx,
            "y": cy,
            "area": float(area),
            "circularity": float(circularity),
            "ratio": float(ratio),
            "brightness": local_brightness,
        })

    if len(pips) >= 3:
        median_area = float(np.median([p["area"] for p in pips]))
        pips = [
            p for p in pips
            if 0.40 * median_area <= p["area"] <= 2.20 * median_area
        ]

    return pips


def remove_duplicates(pips):
    result = []
    for pip in sorted(
        pips,
        key=lambda item: (item["circularity"], item["area"]),
        reverse=True,
    ):
        duplicate = False
        for existing in result:
            distance = np.hypot(pip["x"] - existing["x"], pip["y"] - existing["y"])
            if distance < 10:
                duplicate = True
                break
        if not duplicate:
            result.append(pip)
    return result


def validate_group(group):
    count = len(group)
    if not 1 <= count <= 6:
        return 0.0

    centers = np.array([[pip["x"], pip["y"]] for pip in group], dtype=np.float32)
    areas = np.array([pip["area"] for pip in group], dtype=np.float32)
    circularities = np.array([pip["circularity"] for pip in group], dtype=np.float32)

    if len(centers) > 1:
        distances = []
        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                distances.append(np.linalg.norm(centers[i] - centers[j]))

        if min(distances) < 11:
            return 0.0

        span_x = float(np.max(centers[:, 0]) - np.min(centers[:, 0]))
        span_y = float(np.max(centers[:, 1]) - np.min(centers[:, 1]))
        if span_x > WARP_SIZE * 0.76 or span_y > WARP_SIZE * 0.76:
            return 0.0

    mean_area = float(np.mean(areas))
    if mean_area <= 0:
        return 0.0

    area_variation = float(np.std(areas) / mean_area)
    if area_variation > 0.50:
        return 0.0

    shape_score = float(np.mean(circularities))
    size_score = 1.0 - min(area_variation, 1.0)

    return float(np.clip(0.55 * shape_score + 0.45 * size_score, 0.0, 1.0))


def _separate_bright_top_face(pips):
    """
    If a 3D die shows e.g. 5 pips on the illuminated top face + 1 pip on a
    shaded side face (total 6 pips), separates the brighter upper top-face group
    so a 5 is never miscounted as 6.
    """
    if len(pips) < 2:
        return None

    brights = np.array([p["brightness"] for p in pips], dtype=np.float32)
    max_b = float(np.max(brights))
    min_b = float(np.min(brights))

    # Significant illumination difference between top face and shaded side face
    if (max_b - min_b) >= 20.0:
        cutoff = (max_b + min_b) * 0.5
        top_cand = [p for p in pips if p["brightness"] >= cutoff]
        side_cand = [p for p in pips if p["brightness"] < cutoff]
        if 1 <= len(top_cand) <= 6 and len(side_cand) >= 1:
            if np.mean([p["y"] for p in top_cand]) <= np.mean([p["y"] for p in side_cand]) + 15.0:
                if validate_group(top_cand) >= 0.62:
                    return top_cand

    return None


def select_top_face_pips(pips):
    """
    Separates physical TOP-face pips from shaded side-face pips using:
    1. Illumination + orientation split (prevents 5 top + 1 side from becoming 6)
    2. Perspective foreshortening check (top-face pips have w/h >= 1.24)
    3. Single-face top-down check when all pips share uniform face lighting
    4. Spatial + surface-brightness k-means clustering fallback
    """
    n = len(pips)
    if n == 0:
        return None
    if n == 1:
        return pips

    # First check if pips split into a bright top face and a shaded side face
    split_top = _separate_bright_top_face(pips)
    if split_top is not None:
        return split_top

    # Check angled 3D foreshortening: top-face pips are wider than tall (ratio >= 1.24)
    horizontal_pips = [p for p in pips if p["ratio"] >= 1.24]
    vertical_or_round = [p for p in pips if p["ratio"] < 1.15]
    if 1 <= len(horizontal_pips) <= 6 and len(vertical_or_round) >= 1:
        mean_y = float(np.mean([p["y"] for p in horizontal_pips]))
        if mean_y <= WARP_SIZE * 0.70 and validate_group(horizontal_pips) >= 0.62:
            return horizontal_pips

    centers = np.array([[p["x"], p["y"]] for p in pips], dtype=np.float32)
    span_x = float(np.max(centers[:, 0]) - np.min(centers[:, 0]))
    span_y = float(np.max(centers[:, 1]) - np.min(centers[:, 1]))

    # Single visible face (top-down view with uniform lighting)
    if n <= 6 and span_x <= WARP_SIZE * 0.68 and span_y <= WARP_SIZE * 0.68:
        if validate_group(pips) >= 0.62:
            return pips

    if len(horizontal_pips) > 6:
        horizontal_pips.sort(key=lambda p: (p["y"] + abs(p["x"] - WARP_SIZE * 0.5) * 0.5))
        trimmed = horizontal_pips[:6]
        if validate_group(trimmed) >= 0.62:
            return trimmed

    # Spatial + surface brightness k-means clustering fallback
    features = np.array(
        [[p["x"], p["y"], p["ratio"] * 60.0, p["brightness"] * 0.50] for p in pips],
        dtype=np.float32,
    )

    best_group = None
    best_score = -1.0

    for k in range(2, min(3, n) + 1):
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        best_labels = None
        best_compactness = float("inf")

        for seed in range(5):
            cv2.setRNGSeed(seed + 17)
            compactness, labels, _ = cv2.kmeans(
                features, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS
            )
            if compactness < best_compactness:
                best_compactness = compactness
                best_labels = labels.flatten()

        if best_labels is None:
            continue

        groups = [
            [pips[i] for i in range(n) if best_labels[i] == gid]
            for gid in range(k)
        ]
        groups = [g for g in groups if g]

        for group in groups:
            geom = validate_group(group)
            if geom < 0.62:
                continue

            mean_y = float(np.mean([p["y"] for p in group]))
            if mean_y > WARP_SIZE * 0.66:
                continue

            mean_bright = float(np.mean([p["brightness"] for p in group])) / 255.0
            y_pref = 1.0 - (mean_y / float(WARP_SIZE))
            score = 0.45 * geom + 0.35 * y_pref + 0.20 * mean_bright
            if score > best_score:
                best_score = score
                best_group = group

    return best_group


def recognize_from_mask(mask, gray):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    pips = remove_duplicates(extract_pips(cleaned, gray=gray))
    if not pips or len(pips) > 12:
        return None

    top_group = select_top_face_pips(pips)
    if top_group is None:
        return None

    count = len(top_group)
    confidence = validate_group(top_group)
    if not 1 <= count <= 6 or confidence < 0.62:
        return None

    return {
        "count": count,
        "confidence": confidence,
        "total_pips": len(pips),
    }


def recognize_face(die_image):
    result = empty_result()
    try:
        image = prepare_image(die_image)
        if image is None:
            result["status"] = "INVALID_IMAGE"
            return result

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Reject non-dice background objects before counting pips
        if not verify_die_surface(gray):
            result["status"] = "NON_DIE_SURFACE"
            return result

        masks = create_threshold_masks(gray)
        candidates = []

        for index, mask in enumerate(masks):
            detected = recognize_from_mask(mask, gray)
            if detected is None:
                _log(f"Method {index + 1}: No reliable top-face group")
                continue
            candidates.append(detected)

        if not candidates:
            return result

        counts = {}
        for candidate in candidates:
            counts.setdefault(candidate["count"], []).append(candidate["confidence"])

        # Priority 1: Multi-method consensus (>= 2 threshold masks agree)
        accepted = [
            (count, scores)
            for count, scores in counts.items()
            if len(scores) >= 2
        ]

        if accepted:
            accepted.sort(
                key=lambda item: (len(item[1]), np.mean(item[1])),
                reverse=True,
            )
            count, scores = accepted[0]
            confidence = float(np.mean(scores))
        else:
            # Priority 2: Single high-confidence method fallback (>= 0.72)
            strong_single = [
                (count, scores)
                for count, scores in counts.items()
                if max(scores) >= 0.72
            ]
            if not strong_single:
                return result

            strong_single.sort(key=lambda item: max(item[1]), reverse=True)
            count, scores = strong_single[0]
            confidence = float(max(scores))

        result["face"] = int(count)
        result["dots"] = int(count)
        result["confidence"] = round(confidence, 3)
        result["status"] = "VALIDATED"
        return result

    except Exception as error:
        _log("Face recognition error:", error)
        result["status"] = "PROCESSING_ERROR"
        return result