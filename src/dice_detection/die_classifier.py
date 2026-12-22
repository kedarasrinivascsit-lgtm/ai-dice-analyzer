from pathlib import Path
import cv2
import numpy as np

try:
    import joblib
    from sklearn.ensemble import ExtraTreesClassifier
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

RECT_SIZE = 128
MODEL_PATH = Path(__file__).resolve().parents[2] / "results" / "die_gate_model_v5.joblib"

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
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def rectify_top_face(crop_bgr):
    """
    Phase 3 Top-Face Extraction:
    1. Isolates the dominant top-face contour from background and shaded side faces.
    2. Warps 4-corner polygons via perspective homography, or deskews rounded-corner
       dice via minAreaRect into a flat 128x128 canonical top-face square.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None

    h, w = crop_bgr.shape[:2]
    if h < 14 or w < 14:
        return None

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    p75 = float(np.percentile(blurred, 75))
    p25 = float(np.percentile(blurred, 25))
    p50 = float(np.percentile(blurred, 50))
    is_light_die = abs(p75 - p50) <= abs(p25 - p50)

    if is_light_die:
        thresh_val = max(35, p75 - 26.0)
        _, face_mask = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)
    else:
        thresh_val = min(220, p25 + 26.0)
        _, face_mask = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY_INV)

    kernel = cv2.getStructuringElement(cv2.MORPH_CLOSE, (5, 5))
    face_mask = cv2.morphologyEx(face_mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(face_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        area_ratio = cv2.contourArea(largest) / float(w * h)
        if 0.35 <= area_ratio <= 0.94:
            peri = cv2.arcLength(largest, True)
            approx = cv2.approxPolyDP(largest, 0.045 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                src_pts = _order_quad_points(approx.reshape(4, 2).astype(np.float32))
                dst_pts = np.array(
                    [[0, 0], [RECT_SIZE - 1, 0], [RECT_SIZE - 1, RECT_SIZE - 1], [0, RECT_SIZE - 1]],
                    dtype=np.float32,
                )
                M = cv2.getPerspectiveTransform(src_pts, dst_pts)
                return cv2.warpPerspective(crop_bgr, M, (RECT_SIZE, RECT_SIZE))

            # Fallback for rounded-corner rotated dice: deskew using minAreaRect
            rect_box = cv2.minAreaRect(largest)
            box_w, box_h = rect_box[1]
            if box_w >= 12 and box_h >= 12 and 0.65 <= (box_w / float(box_h)) <= 1.54:
                box_pts = cv2.boxPoints(rect_box).astype(np.float32)
                src_pts = _order_quad_points(box_pts)
                dst_pts = np.array(
                    [[0, 0], [RECT_SIZE - 1, 0], [RECT_SIZE - 1, RECT_SIZE - 1], [0, RECT_SIZE - 1]],
                    dtype=np.float32,
                )
                M = cv2.getPerspectiveTransform(src_pts, dst_pts)
                return cv2.warpPerspective(crop_bgr, M, (RECT_SIZE, RECT_SIZE))

    ix, iy = max(1, int(w * 0.05)), max(1, int(h * 0.05))
    trimmed = crop_bgr[iy : h - iy, ix : w - ix]
    if trimmed.size == 0:
        trimmed = crop_bgr
    interp = cv2.INTER_CUBIC if max(h, w) < RECT_SIZE else cv2.INTER_AREA
    return cv2.resize(trimmed, (RECT_SIZE, RECT_SIZE), interpolation=interp)


def _is_light_die_body(blurred_gray):
    """
    Determines whether the die body is lighter than its pips (white die / dark pips)
    or darker than its pips (blue/colored die / white pips).
    """
    ring = np.zeros_like(blurred_gray, dtype=bool)
    ring[12 : RECT_SIZE - 12, 12 : RECT_SIZE - 12] = True
    ring[22 : RECT_SIZE - 22, 22 : RECT_SIZE - 22] = False
    body_tone = float(np.median(blurred_gray[ring]))

    core = blurred_gray[18 : RECT_SIZE - 18, 18 : RECT_SIZE - 18]
    p3, p97 = np.percentile(core, [3, 97])
    return abs(body_tone - p3) >= abs(p97 - body_tone)


def extract_rectified_pips(rect_bgr):
    """
    Phase 4 Pip Detection:
    Extracts circular pips inside the rectified 128x128 top face using
    polarity-aware multi-threshold consensus (Otsu + Adaptive + CLAHE).
    """
    gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    is_light_die = _is_light_die_body(blurred)
    inv_flag = cv2.THRESH_BINARY_INV if is_light_die else cv2.THRESH_BINARY
    c1 = 7 if is_light_die else -7
    c2 = 8 if is_light_die else -8
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4)).apply(blurred)

    masks = [
        cv2.threshold(blurred, 0, 255, inv_flag + cv2.THRESH_OTSU)[1],
        cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, inv_flag, 35, c1),
        cv2.adaptiveThreshold(clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, inv_flag, 35, c2),
    ]

    vote_buckets = []

    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not 12 <= area <= 650:
                continue
            peri = cv2.arcLength(cnt, True)
            if peri <= 0:
                continue
            circ = 4.0 * np.pi * area / (peri * peri)
            if circ < 0.55:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 3 or bh < 3 or not (0.48 <= bw / float(bh) <= 2.15):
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
            if contrast < 24.0:
                continue

            matched = False
            for b in vote_buckets:
                if np.hypot(b["cx"] - cx, b["cy"] - cy) < 0.09:
                    b["votes"] += 1
                    b["cx"] = (b["cx"] + cx) * 0.5
                    b["cy"] = (b["cy"] + cy) * 0.5
                    b["area"] = (b["area"] + area) * 0.5
                    b["circ"] = max(b["circ"], circ)
                    matched = True
                    break
            if not matched:
                vote_buckets.append({
                    "cx": cx,
                    "cy": cy,
                    "area": float(area),
                    "circ": float(circ),
                    "votes": 1,
                })

    confirmed = [b for b in vote_buckets if b["votes"] >= 2]
    if len(confirmed) >= 2:
        med_area = float(np.median([p["area"] for p in confirmed]))
        confirmed = [p for p in confirmed if 0.40 * med_area <= p["area"] <= 2.15 * med_area]

    return confirmed


def _filter_top_face_pips(pips):
    """
    Excludes lower-edge side-face pips when a 3D angled die shows both top
    and side faces inside one bounding box.
    """
    if len(pips) <= 1:
        return pips

    ys = np.array([p["cy"] for p in pips], dtype=np.float32)
    if (np.max(ys) - np.min(ys)) > 0.58 and len(pips) >= 3:
        upper = [p for p in pips if p["cy"] <= 0.72]
        if 1 <= len(upper) <= 6 and len(upper) < len(pips):
            return upper
    return pips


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
        if span_xy[axis] >= 0.22:
            norm_pts[:, axis] = 0.24 + ((pts[:, axis] - min_xy[axis]) / span_xy[axis]) * 0.52
        else:
            norm_pts[:, axis] = 0.50 + (pts[:, axis] - np.mean(pts[:, axis]))

    assigned_cells = set()
    snap_errors = []

    for pt in norm_pts:
        dists = np.linalg.norm(GRID_CENTERS - pt, axis=1)
        nearest_cell = int(np.argmin(dists))
        min_dist = float(dists[nearest_cell])

        if min_dist > 0.16 or nearest_cell in assigned_cells:
            return None, 0.0, 1.0

        assigned_cells.add(nearest_cell)
        snap_errors.append(min_dist)

    occupied = frozenset(assigned_cells)
    for face_val, valid_masks in CANONICAL_D6_MASKS.items():
        if occupied in valid_masks:
            mean_err = float(np.mean(snap_errors))
            circ_score = float(np.mean([p["circ"] for p in pips]))
            align_score = float(np.clip((1.0 - mean_err / 0.18) * 0.6 + circ_score * 0.4, 0.0, 1.0))
            return face_val, align_score, mean_err

    return None, 0.0, 1.0


def extract_die_features(rect_bgr, pips=None, snap_err=1.0):
    gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lab = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    core_gray = gray[14 : RECT_SIZE - 14, 14 : RECT_SIZE - 14]
    p10, p25, p50, p75, p90 = np.percentile(core_gray, [10, 25, 50, 75, 90])
    body_tone = p75 if abs(p75 - p50) <= abs(p25 - p50) else p25
    uniform_ratio = float(np.mean(np.abs(core_gray - body_tone) <= 32.0))
    contrast_span = float(p90 - p10) / 255.0

    a_std = float(np.std(lab[14 : RECT_SIZE - 14, 14 : RECT_SIZE - 14, 1])) / 64.0
    b_std = float(np.std(lab[14 : RECT_SIZE - 14, 14 : RECT_SIZE - 14, 2])) / 64.0

    ring_mask = np.zeros((RECT_SIZE, RECT_SIZE), dtype=bool)
    ring_mask[12 : RECT_SIZE - 12, 12 : RECT_SIZE - 12] = True
    ring_mask[20 : RECT_SIZE - 20, 20 : RECT_SIZE - 20] = False
    border_uniform = float(np.mean(np.abs(gray[ring_mask] - body_tone) <= 36.0))

    edges = cv2.Canny(core_gray.astype(np.uint8), 50, 140)
    edge_density = float(np.mean(edges > 0))

    cell_stds = []
    step = RECT_SIZE // 3
    for r in range(3):
        for c in range(3):
            patch = gray[r * step : (r + 1) * step, c * step : (c + 1) * step]
            cell_stds.append(float(np.std(patch)) / 64.0)

    _, bin_mask = cv2.threshold(core_gray.astype(np.uint8), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    hu = cv2.HuMoments(cv2.moments(bin_mask)).flatten()
    hu_log = [-np.sign(h) * np.log10(max(abs(h), 1e-12)) / 10.0 for h in hu]

    if pips is None:
        pips = extract_rectified_pips(rect_bgr)
    pip_cnt = len(pips)
    mean_circ = float(np.mean([p["circ"] for p in pips])) if pips else 0.0
    area_cv = (
        float(np.std([p["area"] for p in pips]) / max(np.mean([p["area"] for p in pips]), 1.0))
        if pip_cnt >= 2
        else 0.0
    )

    feats = [
        uniform_ratio,
        contrast_span,
        a_std,
        b_std,
        border_uniform,
        edge_density,
        pip_cnt / 6.0,
        mean_circ,
        area_cv,
        float(snap_err),
    ] + cell_stds + hu_log + [0.0] * 6

    return np.array(feats[:32], dtype=np.float32)


class DieGateClassifier:
    def __init__(self):
        self.model = None
        if SKLEARN_AVAILABLE:
            if MODEL_PATH.exists():
                try:
                    self.model = joblib.load(MODEL_PATH)
                except Exception:
                    self.model = None
            if self.model is None:
                self._bootstrap_and_save()

    def _synthesize_sample(self, face_val, is_positive=True, rng=None):
        rng = rng or np.random.default_rng(42)
        bg_tone = int(rng.integers(40, 235))
        img = np.full((RECT_SIZE, RECT_SIZE, 3), bg_tone, dtype=np.uint8)

        style = int(rng.integers(0, 3))
        if style == 0:
            body_bgr = (int(rng.integers(195, 248)), int(rng.integers(195, 248)), int(rng.integers(195, 248)))
            pip_bgr = (int(rng.integers(15, 60)), int(rng.integers(15, 60)), int(rng.integers(15, 60)))
        elif style == 1:
            body_bgr = (int(rng.integers(20, 140)), int(rng.integers(30, 130)), int(rng.integers(120, 220)))
            pip_bgr = (int(rng.integers(220, 255)), int(rng.integers(220, 255)), int(rng.integers(220, 255)))
        else:
            body_bgr = (int(rng.integers(20, 75)), int(rng.integers(20, 75)), int(rng.integers(20, 75)))
            pip_bgr = (int(rng.integers(210, 252)), int(rng.integers(210, 252)), int(rng.integers(210, 252)))

        pad = int(rng.integers(0, 12))
        cv2.rectangle(img, (pad, pad), (RECT_SIZE - pad, RECT_SIZE - pad), body_bgr, -1)

        grad = np.linspace(-14, 14, RECT_SIZE, dtype=np.float32)[None, :, None]
        img = np.clip(img.astype(np.float32) + grad, 0, 255).astype(np.uint8)

        if is_positive:
            masks = CANONICAL_D6_MASKS[face_val]
            chosen = masks[int(rng.integers(0, len(masks)))]
            pip_r = int(rng.integers(6, 12))
            scale_jit = rng.uniform(0.88, 1.06)
            jitter = rng.normal(0.0, 0.022, size=(len(chosen), 2))
            for idx, cell_id in enumerate(chosen):
                gx = 0.50 + (GRID_CENTERS[cell_id][0] - 0.50) * scale_jit + jitter[idx, 0]
                gy = 0.50 + (GRID_CENTERS[cell_id][1] - 0.50) * scale_jit + jitter[idx, 1]
                cx = int(np.clip(gx, 0.14, 0.86) * RECT_SIZE)
                cy = int(np.clip(gy, 0.14, 0.86) * RECT_SIZE)
                cv2.circle(img, (cx, cy), pip_r, pip_bgr, -1, lineType=cv2.LINE_AA)
        else:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                for _ in range(int(rng.integers(8, 22))):
                    x1, y1 = int(rng.integers(5, 110)), int(rng.integers(5, 110))
                    cv2.rectangle(img, (x1, y1), (x1 + 14, y1 + 8), pip_bgr, -1)
            elif mode == 1:
                for _ in range(int(rng.integers(2, 8))):
                    cx, cy = int(rng.integers(16, 112)), int(rng.integers(16, 112))
                    cv2.circle(img, (cx, cy), int(rng.integers(4, 13)), pip_bgr, -1)
            elif mode == 2:
                pass
            else:
                cv2.line(img, (0, 20), (128, 110), pip_bgr, 18)

        if rng.random() < 0.45:
            img = cv2.GaussianBlur(img, (3, 3), 0)
        noise = rng.normal(0, 4.5, size=img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return img

    def _bootstrap_and_save(self):
        rng = np.random.default_rng(2032)
        X, y = [], []

        for _ in range(540):
            face = int(rng.integers(1, 7))
            pos_img = self._synthesize_sample(face, is_positive=True, rng=rng)
            pips = extract_rectified_pips(pos_img)
            _, _, err = match_canonical_3x3_grid(pips)
            X.append(extract_die_features(pos_img, pips=pips, snap_err=err))
            y.append(1)

            neg_img = self._synthesize_sample(face, is_positive=False, rng=rng)
            npips = extract_rectified_pips(neg_img)
            _, _, nerr = match_canonical_3x3_grid(npips)
            X.append(extract_die_features(neg_img, pips=npips, snap_err=nerr))
            y.append(0)

        clf = ExtraTreesClassifier(n_estimators=90, max_depth=11, random_state=42)
        clf.fit(np.array(X, dtype=np.float32), np.array(y, dtype=np.int32))
        self.model = clf
        try:
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(clf, MODEL_PATH)
        except Exception:
            pass

    def predict_die_probability(self, rect_bgr, pips, snap_err):
        feats = extract_die_features(rect_bgr, pips=pips, snap_err=snap_err)
        if self.model is not None:
            prob = float(self.model.predict_proba(feats.reshape(1, -1))[0][1])
            return prob

        uniform_ratio = feats[0]
        border_uniform = feats[4]
        mean_circ = feats[7]
        if uniform_ratio < 0.54 or border_uniform < 0.55 or mean_circ < 0.55 or snap_err > 0.16:
            return 0.0
        return float(np.clip(0.45 * uniform_ratio + 0.30 * mean_circ + 0.25 * (1.0 - snap_err / 0.18), 0.0, 1.0))


_GATE_CLASSIFIER = None


def get_die_gate_classifier():
    global _GATE_CLASSIFIER
    if _GATE_CLASSIFIER is None:
        _GATE_CLASSIFIER = DieGateClassifier()
    return _GATE_CLASSIFIER


def verify_and_classify_die(crop_bgr, min_die_prob=0.52):
    if crop_bgr is None or crop_bgr.size == 0:
        return False, None, 0.0

    h, w = crop_bgr.shape[:2]
    crops_to_try = [crop_bgr]
    if h >= 32 and w >= 28:
        crops_to_try.append(crop_bgr[: int(h * 0.76), :])

    gate = get_die_gate_classifier()
    best_result = (False, None, 0.0)

    for sub_crop in crops_to_try:
        rect = rectify_top_face(sub_crop)
        if rect is None:
            continue

        pips = extract_rectified_pips(rect)
        face_val, align_score, snap_err = match_canonical_3x3_grid(pips)
        if face_val is None:
            continue

        die_prob = gate.predict_die_probability(rect, pips, snap_err)
        if die_prob >= min_die_prob:
            final_conf = round(0.55 * die_prob + 0.45 * align_score, 3)
            if final_conf > best_result[2]:
                best_result = (True, int(face_val), final_conf)

    return best_result