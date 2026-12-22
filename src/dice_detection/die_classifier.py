import cv2
import numpy as np

RECT_SIZE = 128

CANONICAL_D6_MASKS = {
    1: [frozenset({4})],
    2: [
        frozenset({0, 8}),
        frozenset({2, 6}),
    ],
    3: [
        frozenset({0, 4, 8}),
        frozenset({2, 4, 6}),
    ],
    4: [
        frozenset({0, 2, 6, 8}),
    ],
    5: [
        frozenset({0, 2, 4, 6, 8}),
    ],
    6: [
        frozenset({0, 3, 6, 2, 5, 8}),
        frozenset({0, 1, 2, 6, 7, 8}),
    ],
}

GRID_CENTERS = np.array(
    [
        [0.24, 0.24], [0.50, 0.24], [0.76, 0.24],
        [0.24, 0.50], [0.50, 0.50], [0.76, 0.50],
        [0.24, 0.76], [0.50, 0.76], [0.76, 0.76],
    ],
    dtype=np.float32,
)


def _order_quad_points(pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    order = np.argsort(angles)
    ordered = pts[order]
    tl_idx = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -tl_idx, axis=0)


def rectify_top_face(crop_bgr, return_angle=False):
    if crop_bgr is None or crop_bgr.size == 0:
        return (None, 0.0) if return_angle else None

    h, w = crop_bgr.shape[:2]
    if h < 14 or w < 14:
        return (None, 0.0) if return_angle else None

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    border_vals = np.concatenate([blurred[0, :], blurred[-1, :], blurred[:, 0], blurred[:, -1]])
    center_patch = blurred[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
    bg_lum = float(np.median(border_vals))
    fg_lum = float(np.median(center_patch))

    if abs(fg_lum - bg_lum) >= 14.0:
        mid_thresh = (fg_lum + bg_lum) * 0.5
        if fg_lum > bg_lum:
            _, face_mask = cv2.threshold(blurred, mid_thresh, 255, cv2.THRESH_BINARY)
        else:
            _, face_mask = cv2.threshold(blurred, mid_thresh, 255, cv2.THRESH_BINARY_INV)
    else:
        p75 = float(np.percentile(blurred, 75))
        p25 = float(np.percentile(blurred, 25))
        p50 = float(np.percentile(blurred, 50))
        is_light_die = abs(p75 - p50) <= abs(p25 - p50)
        if is_light_die:
            _, face_mask = cv2.threshold(blurred, max(35, p75 - 24.0), 255, cv2.THRESH_BINARY)
        else:
            _, face_mask = cv2.threshold(blurred, min(220, p25 + 24.0), 255, cv2.THRESH_BINARY_INV)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    face_mask = cv2.morphologyEx(face_mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(face_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        area_ratio = cv2.contourArea(largest) / float(w * h)
        if 0.28 <= area_ratio <= 0.96:
            rect_box = cv2.minAreaRect(largest)
            box_w, box_h = rect_box[1]
            yaw_deg = float(rect_box[2])
            if box_w >= 12 and box_h >= 12 and 0.55 <= (box_w / float(box_h)) <= 1.80:
                box_pts = cv2.boxPoints(rect_box).astype(np.float32)
                src_pts = _order_quad_points(box_pts)
                dst_pts = np.array(
                    [[0, 0], [RECT_SIZE - 1, 0], [RECT_SIZE - 1, RECT_SIZE - 1], [0, RECT_SIZE - 1]],
                    dtype=np.float32,
                )
                M = cv2.getPerspectiveTransform(src_pts, dst_pts)
                warped = cv2.warpPerspective(crop_bgr, M, (RECT_SIZE, RECT_SIZE))
                return (warped, yaw_deg) if return_angle else warped

    ix, iy = max(1, int(w * 0.06)), max(1, int(h * 0.06))
    trimmed = crop_bgr[iy : h - iy, ix : w - ix]
    if trimmed.size == 0:
        trimmed = crop_bgr
    interp = cv2.INTER_CUBIC if max(h, w) < RECT_SIZE else cv2.INTER_AREA
    resized = cv2.resize(trimmed, (RECT_SIZE, RECT_SIZE), interpolation=interp)
    return (resized, 0.0) if return_angle else resized


def _is_light_die_body(blurred_gray):
    ring = np.zeros_like(blurred_gray, dtype=bool)
    ring[14 : RECT_SIZE - 14, 14 : RECT_SIZE - 14] = True
    ring[26 : RECT_SIZE - 26, 26 : RECT_SIZE - 26] = False
    body_tone = float(np.median(blurred_gray[ring]))

    core = blurred_gray[18 : RECT_SIZE - 18, 18 : RECT_SIZE - 18]
    p3, p97 = np.percentile(core, [3, 97])
    return abs(body_tone - p3) >= abs(p97 - body_tone)


def extract_rectified_pips(rect_bgr):
    """
    Extracts circular pips using multi-threshold consensus across L*a*b* lightness
    and grayscale CLAHE, with strict inter-pip size consistency to reject glare specks.
    """
    lab_l = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    blurred_l = cv2.GaussianBlur(lab_l, (3, 3), 0)

    is_light_die = _is_light_die_body(blurred)
    inv_flag = cv2.THRESH_BINARY_INV if is_light_die else cv2.THRESH_BINARY
    c1 = 6 if is_light_die else -6
    c2 = 7 if is_light_die else -7
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(4, 4)).apply(blurred_l)

    masks = [
        cv2.threshold(blurred, 0, 255, inv_flag + cv2.THRESH_OTSU)[1],
        cv2.threshold(blurred_l, 0, 255, inv_flag + cv2.THRESH_OTSU)[1],
        cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, inv_flag, 35, c1),
        cv2.adaptiveThreshold(clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, inv_flag, 35, c2),
    ]

    vote_buckets = []

    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not 12 <= area <= 720:
                continue
            peri = cv2.arcLength(cnt, True)
            if peri <= 0:
                continue
            circ = 4.0 * np.pi * area / (peri * peri)
            if circ < 0.54:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 4 or bh < 4 or not (0.50 <= bw / float(bh) <= 2.00):
                continue
            cx = (x + bw * 0.5) / float(RECT_SIZE)
            cy = (y + bh * 0.5) / float(RECT_SIZE)
            if not (0.08 <= cx <= 0.92 and 0.08 <= cy <= 0.92):
                continue

            patch = blurred[
                max(0, y - 5) : min(RECT_SIZE, y + bh + 5),
                max(0, x - 5) : min(RECT_SIZE, x + bw + 5),
            ]
            pip_core = blurred[y : y + bh, x : x + bw]
            if patch.size == 0 or pip_core.size == 0:
                continue
            contrast = abs(
                float(np.percentile(patch, 80 if is_light_die else 20))
                - float(np.median(pip_core))
            )
            if contrast < 18.0:
                continue

            matched = False
            for b in vote_buckets:
                if np.hypot(b["cx"] - cx, b["cy"] - cy) < 0.11:
                    b["votes"] += 1
                    b["cx"] = (b["cx"] + cx) * 0.5
                    b["cy"] = (b["cy"] + cy) * 0.5
                    b["area"] = (b["area"] + area) * 0.5
                    b["circ"] = max(b["circ"], circ)
                    b["contrast"] = max(b["contrast"], contrast)
                    matched = True
                    break
            if not matched:
                vote_buckets.append({
                    "cx": cx,
                    "cy": cy,
                    "area": float(area),
                    "circ": float(circ),
                    "contrast": float(contrast),
                    "votes": 1,
                })

    confirmed = [b for b in vote_buckets if b["votes"] >= 2]
    if len(confirmed) >= 2:
        # Use upper-median area so a single tiny glare dot doesn't skew the pip size baseline
        areas_sorted = sorted(p["area"] for p in confirmed)
        ref_area = float(areas_sorted[len(areas_sorted) // 2])
        confirmed = [p for p in confirmed if 0.45 * ref_area <= p["area"] <= 2.15 * ref_area]

    return confirmed


def _filter_top_face_pips(pips):
    if len(pips) <= 1:
        return pips

    ys = np.array([p["cy"] for p in pips], dtype=np.float32)
    if (np.max(ys) - np.min(ys)) > 0.56 and len(pips) >= 3:
        upper = [p for p in pips if p["cy"] <= 0.72]
        if 1 <= len(upper) <= 6 and len(upper) < len(pips):
            return upper
    return pips


def _validate_geometric_invariants(face_val, pts):
    """
    Verifies structural geometry of the recognized face (1..6) so mis-snapped
    pips (e.g., 3 pips + 1 edge speck pretending to be 4) are strictly rejected.
    """
    n = len(pts)
    if face_val == 1:
        return n == 1 and float(np.linalg.norm(pts[0] - np.array([0.50, 0.50]))) <= 0.22

    if face_val == 2:
        if n != 2:
            return False
        dist = float(np.linalg.norm(pts[0] - pts[1]))
        mid = (pts[0] + pts[1]) * 0.5
        return dist >= 0.42 and float(np.linalg.norm(mid - np.array([0.50, 0.50]))) <= 0.22

    if face_val == 3:
        if n != 3:
            return False
        # Sort along principal axis; middle pip must sit near the line between endpoints
        d01 = np.linalg.norm(pts[0] - pts[1])
        d02 = np.linalg.norm(pts[0] - pts[2])
        d12 = np.linalg.norm(pts[1] - pts[2])
        if d02 >= d01 and d02 >= d12:
            a, m, b = pts[0], pts[1], pts[2]
        elif d01 >= d02 and d01 >= d12:
            a, m, b = pts[0], pts[2], pts[1]
        else:
            a, m, b = pts[1], pts[0], pts[2]
        expected_mid = (a + b) * 0.5
        collinear_err = float(np.linalg.norm(m - expected_mid))
        return collinear_err <= 0.14

    if face_val == 4:
        if n != 4:
            return False
        center = np.mean(pts, axis=0)
        # No pip should sit in the middle of a 4-face
        min_center_dist = float(np.min(np.linalg.norm(pts - center, axis=1)))
        return min_center_dist >= 0.20

    if face_val == 5:
        if n != 5:
            return False
        center = np.mean(pts, axis=0)
        dists = np.linalg.norm(pts - center, axis=1)
        # Exactly one pip at center and 4 outer corners
        return float(np.min(dists)) <= 0.15 and float(np.sort(dists)[1]) >= 0.22

    if face_val == 6:
        return n == 6

    return False


def match_canonical_3x3_grid(pips):
    pips = _filter_top_face_pips(pips)
    n = len(pips)
    if not (1 <= n <= 6):
        return None, 0.0, 1.0

    pts = np.array([[p["cx"], p["cy"]] for p in pips], dtype=np.float32)

    if n == 1:
        dist = float(np.linalg.norm(pts[0] - np.array([0.50, 0.50], dtype=np.float32)))
        if dist > 0.22:
            return None, 0.0, 1.0
        circ_score = float(pips[0]["circ"])
        align_score = float(np.clip((1.0 - dist / 0.24) * 0.6 + circ_score * 0.4, 0.0, 1.0))
        return 1, align_score, dist

    min_xy = np.min(pts, axis=0)
    max_xy = np.max(pts, axis=0)
    span_xy = max_xy - min_xy

    norm_pts = pts.copy()
    for axis in (0, 1):
        if span_xy[axis] >= 0.18:
            norm_pts[:, axis] = 0.24 + ((pts[:, axis] - min_xy[axis]) / span_xy[axis]) * 0.52
        else:
            norm_pts[:, axis] = 0.50 + (pts[:, axis] - np.mean(pts[:, axis]))

    assigned_cells = set()
    snap_errors = []

    for pt in norm_pts:
        dists = np.linalg.norm(GRID_CENTERS - pt, axis=1)
        nearest_cell = int(np.argmin(dists))
        min_dist = float(dists[nearest_cell])

        if min_dist > 0.18 or nearest_cell in assigned_cells:
            return None, 0.0, 1.0

        assigned_cells.add(nearest_cell)
        snap_errors.append(min_dist)

    occupied = frozenset(assigned_cells)
    for face_val, valid_masks in CANONICAL_D6_MASKS.items():
        if occupied in valid_masks:
            if not _validate_geometric_invariants(face_val, pts):
                return None, 0.0, 1.0
            mean_err = float(np.mean(snap_errors))
            circ_score = float(np.mean([p["circ"] for p in pips]))
            align_score = float(np.clip((1.0 - mean_err / 0.20) * 0.6 + circ_score * 0.4, 0.0, 1.0))
            return face_val, align_score, mean_err

    return None, 0.0, 1.0


def _score_die_face_body(rect_bgr, pips, snap_err):
    gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    core_gray = gray[18 : RECT_SIZE - 18, 18 : RECT_SIZE - 18]
    p25, p50, p75 = np.percentile(core_gray, [25, 50, 75])
    body_tone = p75 if abs(p75 - p50) <= abs(p25 - p50) else p25
    uniform_ratio = float(np.mean(np.abs(core_gray - body_tone) <= 44.0))

    ring_mask = np.zeros((RECT_SIZE, RECT_SIZE), dtype=bool)
    ring_mask[14 : RECT_SIZE - 14, 14 : RECT_SIZE - 14] = True
    ring_mask[26 : RECT_SIZE - 26, 26 : RECT_SIZE - 26] = False
    border_uniform = float(np.mean(np.abs(gray[ring_mask] - body_tone) <= 48.0))

    mean_circ = float(np.mean([p["circ"] for p in pips])) if pips else 0.0
    if uniform_ratio < 0.38 or border_uniform < 0.36 or mean_circ < 0.52 or snap_err > 0.18:
        return 0.0

    prob = (
        0.36 * uniform_ratio
        + 0.22 * border_uniform
        + 0.24 * mean_circ
        + 0.18 * max(0.0, 1.0 - snap_err / 0.20)
    )
    return float(np.clip(prob, 0.0, 1.0))


def verify_and_classify_die(crop_bgr, min_die_prob=0.46):
    if crop_bgr is None or crop_bgr.size == 0:
        return False, None, 0.0

    h, w = crop_bgr.shape[:2]

    primary_crops = [crop_bgr]
    if h >= 30 and w >= 26:
        ix, iy = max(2, int(w * 0.06)), max(2, int(h * 0.06))
        primary_crops.append(crop_bgr[iy : h - iy, ix : w - ix])

    best_result = (False, None, 0.0)
    for sub_crop in primary_crops:
        rect = rectify_top_face(sub_crop)
        if rect is None:
            continue
        pips = extract_rectified_pips(rect)
        face_val, align_score, snap_err = match_canonical_3x3_grid(pips)
        if face_val is None:
            continue
        die_prob = _score_die_face_body(rect, pips, snap_err)
        if die_prob >= min_die_prob:
            final_conf = round(0.55 * die_prob + 0.45 * align_score, 3)
            if final_conf > best_result[2]:
                best_result = (True, int(face_val), final_conf)

    if best_result[0]:
        return best_result

    if h >= 30 and w >= 26:
        rect = rectify_top_face(crop_bgr[: int(h * 0.74), :])
        if rect is not None:
            pips = extract_rectified_pips(rect)
            face_val, align_score, snap_err = match_canonical_3x3_grid(pips)
            if face_val is not None:
                die_prob = _score_die_face_body(rect, pips, snap_err)
                if die_prob >= min_die_prob:
                    final_conf = round(0.55 * die_prob + 0.45 * align_score, 3)
                    return (True, int(face_val), final_conf)

    return best_result