import cv2
import numpy as np


WARP_SIZE = 240


def empty_result(status="UNCERTAIN"):
    return {
        "face": None,
        "dots": 0,
        "confidence": 0.0,
        "status": status
    }


def prepare_image(image):

    if image is None or image.size == 0:
        return None

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if image.ndim != 3 or image.shape[2] != 3:
        return None

    h, w = image.shape[:2]

    if h < 30 or w < 30:
        return None

    return cv2.resize(
        image,
        (WARP_SIZE, WARP_SIZE),
        interpolation=cv2.INTER_AREA
    )


def create_threshold_masks(gray):

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    masks = []

    # Method 1: Adaptive Gaussian (best under uneven lighting/shadows)
    adaptive = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        7
    )
    masks.append(adaptive)

    # Method 2: Global Otsu
    _, otsu = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    masks.append(otsu)

    # Method 3: CLAHE + Adaptive (recovers low-contrast pips on bright top faces)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blurred)
    clahe_adaptive = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        9
    )
    masks.append(clahe_adaptive)

    return masks


def extract_pips(mask, gray=None):

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    pips = []
    margin = int(WARP_SIZE * 0.035)

    for contour in contours:

        area = cv2.contourArea(contour)

        if not 18 <= area <= 850:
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

        if w < 4 or h < 4:
            continue

        ratio = w / float(h)

        # Allow foreshortened top-face ovals up to ratio 2.50
        if not 0.45 <= ratio <= 2.50:
            continue

        if circularity < 0.50:
            continue

        if (
            x < margin or
            y < margin or
            x + w > WARP_SIZE - margin or
            y + h > WARP_SIZE - margin
        ):
            continue

        cx = x + w / 2.0
        cy = y + h / 2.0

        local_brightness = 128.0
        if gray is not None:
            rx1 = max(0, x - 6)
            ry1 = max(0, y - 6)
            rx2 = min(WARP_SIZE, x + w + 6)
            ry2 = min(WARP_SIZE, y + h + 6)
            patch = gray[ry1:ry2, rx1:rx2]
            if patch.size > 0:
                local_brightness = float(np.percentile(patch, 80))

        pips.append({
            "x": cx,
            "y": cy,
            "area": float(area),
            "circularity": float(circularity),
            "ratio": float(ratio),
            "brightness": local_brightness
        })

    if len(pips) >= 3:
        median_area = float(np.median([p["area"] for p in pips]))
        pips = [
            p for p in pips
            if 0.30 * median_area <= p["area"] <= 2.60 * median_area
        ]

    return pips


def remove_duplicates(pips):

    result = []

    for pip in sorted(
        pips,
        key=lambda item: (item["circularity"], item["area"]),
        reverse=True
    ):

        duplicate = False

        for existing in result:

            distance = np.hypot(
                pip["x"] - existing["x"],
                pip["y"] - existing["y"]
            )

            if distance < 9:
                duplicate = True
                break

        if not duplicate:
            result.append(pip)

    return result


def validate_group(group):

    count = len(group)

    if not 1 <= count <= 6:
        return 0.0

    centers = np.array(
        [[pip["x"], pip["y"]] for pip in group],
        dtype=np.float32
    )

    areas = np.array(
        [pip["area"] for pip in group],
        dtype=np.float32
    )

    circularities = np.array(
        [pip["circularity"] for pip in group],
        dtype=np.float32
    )

    if len(centers) > 1:

        distances = []

        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                distances.append(
                    np.linalg.norm(centers[i] - centers[j])
                )

        if min(distances) < 9:
            return 0.0

        span_x = float(np.max(centers[:, 0]) - np.min(centers[:, 0]))
        span_y = float(np.max(centers[:, 1]) - np.min(centers[:, 1]))

        if span_x > WARP_SIZE * 0.80 or span_y > WARP_SIZE * 0.80:
            return 0.0

    mean_area = float(np.mean(areas))

    if mean_area <= 0:
        return 0.0

    area_variation = float(np.std(areas) / mean_area)

    if area_variation > 0.70:
        return 0.0

    shape_score = float(np.mean(circularities))
    size_score = 1.0 - min(area_variation, 1.0)

    return float(
        np.clip(
            0.55 * shape_score +
            0.45 * size_score,
            0.0,
            1.0
        )
    )


def select_top_face_pips(pips):
    """
    Separates the physical TOP face pips from shaded side-face pips using:
    1. Single-face check (top-down camera view)
    2. Perspective foreshortening orientation (top-face pips are horizontally
       foreshortened with w/h >= 1.22, while side-face pips have w/h < 1.22)
    3. Spatial + brightness fallback if orientation alone is ambiguous
    """
    n = len(pips)

    if n == 0:
        return None

    if n == 1:
        return pips

    centers = np.array([[p["x"], p["y"]] for p in pips], dtype=np.float32)
    span_x = float(np.max(centers[:, 0]) - np.min(centers[:, 0]))
    span_y = float(np.max(centers[:, 1]) - np.min(centers[:, 1]))

    # Case 1: Single visible face (top-down view)
    if n <= 6 and span_x <= WARP_SIZE * 0.68 and span_y <= WARP_SIZE * 0.68:
        if validate_group(pips) >= 0.55:
            return pips

    # Case 2: Angled 3D die — top-face pips are wider than tall (ratio >= 1.22)
    horizontal_pips = [p for p in pips if p["ratio"] >= 1.22]

    if 1 <= len(horizontal_pips) <= 6:
        # Ensure these pips sit in the upper/middle portion of the die crop
        mean_y = float(np.mean([p["y"] for p in horizontal_pips]))
        if mean_y <= WARP_SIZE * 0.72 and validate_group(horizontal_pips) >= 0.55:
            return horizontal_pips

    # If > 6 horizontal candidates (e.g. a stray noise contour), take up to 6
    # closest to the upper-center of the crop
    if len(horizontal_pips) > 6:
        horizontal_pips.sort(
            key=lambda p: (p["y"] + abs(p["x"] - WARP_SIZE * 0.5) * 0.5)
        )
        trimmed = horizontal_pips[:6]
        if validate_group(trimmed) >= 0.55:
            return trimmed

    # Case 3: Fallback spatial clustering when camera angle has low tilt
    features = np.array(
        [
            [
                p["x"],
                p["y"],
                p["ratio"] * 60.0,
                p["brightness"] * 0.40
            ]
            for p in pips
        ],
        dtype=np.float32
    )

    best_group = None
    best_score = -1.0

    for k in range(2, min(3, n) + 1):
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            100,
            0.2
        )

        best_labels = None
        best_compactness = float("inf")

        for seed in range(5):
            cv2.setRNGSeed(seed + 17)
            compactness, labels, _ = cv2.kmeans(
                features,
                k,
                None,
                criteria,
                5,
                cv2.KMEANS_PP_CENTERS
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
            if geom < 0.55:
                continue

            mean_y = float(np.mean([p["y"] for p in group]))
            if mean_y > WARP_SIZE * 0.68:
                continue

            y_pref = 1.0 - (mean_y / float(WARP_SIZE))
            score = 0.55 * geom + 0.45 * y_pref
            if score > best_score:
                best_score = score
                best_group = group

    return best_group


def recognize_from_mask(mask, gray):

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    cleaned = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    pips = remove_duplicates(
        extract_pips(cleaned, gray=gray)
    )

    if not pips:
        return None

    top_group = select_top_face_pips(pips)

    if top_group is None:
        return None

    count = len(top_group)
    confidence = validate_group(top_group)

    if not 1 <= count <= 6 or confidence < 0.55:
        return None

    return {
        "count": count,
        "confidence": confidence,
        "total_pips": len(pips)
    }


def recognize_face(die_image):

    result = empty_result()

    try:

        print("\n========== FACE DIAGNOSTICS ==========")

        image = prepare_image(die_image)

        if image is None:

            result["status"] = "INVALID_IMAGE"

            print("Invalid input image")
            print("RESULT:", result)
            print("=====================================")

            return result

        print("Input crop:", image.shape)

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        masks = create_threshold_masks(gray)

        candidates = []

        for index, mask in enumerate(masks):

            detected = recognize_from_mask(mask, gray)

            if detected is None:

                print(
                    f"Method {index + 1}: "
                    "No reliable top-face group"
                )

                continue

            print(
                f"Method {index + 1}: "
                f"Total pips={detected['total_pips']}, "
                f"Top-face pips={detected['count']}, "
                f"Geometry={detected['confidence']:.3f}"
            )

            candidates.append(detected)

        if not candidates:

            print("RESULT: NO RELIABLE FACE GROUP")
            print("=====================================")

            return result

        counts = {}

        for candidate in candidates:

            count = candidate["count"]

            counts.setdefault(
                count,
                []
            ).append(candidate["confidence"])

        print("Votes:", counts)

        # Priority 1: Multi-method consensus (>= 2 threshold masks agree)
        accepted = [
            (count, scores)
            for count, scores in counts.items()
            if len(scores) >= 2
        ]

        if accepted:
            accepted.sort(
                key=lambda item: (len(item[1]), np.mean(item[1])),
                reverse=True
            )
            count, scores = accepted[0]
            confidence = float(np.mean(scores))

        else:
            # Priority 2: Single high-confidence method fallback (>= 0.65)
            strong_single = [
                (count, scores)
                for count, scores in counts.items()
                if max(scores) >= 0.65
            ]

            if not strong_single:
                print("RESULT: INSUFFICIENT AGREEMENT")
                print("=====================================")
                return result

            strong_single.sort(
                key=lambda item: max(item[1]),
                reverse=True
            )
            count, scores = strong_single[0]
            confidence = float(max(scores))

        result["face"] = int(count)
        result["dots"] = int(count)
        result["confidence"] = round(
            confidence,
            3
        )
        result["status"] = "VALIDATED"

        print("RESULT:", result)
        print("=====================================")

        return result

    except Exception as error:

        print("Face recognition error:", error)

        result["status"] = "PROCESSING_ERROR"

        return result