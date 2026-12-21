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
MODEL_PATH = Path(__file__).resolve().parents[2] / "results" / "die_gate_model.joblib"

# Exact canonical 3x3 bitmasks for standard d6 faces (row * 3 + col)
CANONICAL_D6_MASKS = {
    1: [frozenset({4})],  # Center
    2: [
        frozenset({0, 8}),  # TL - BR
        frozenset({2, 6}),  # TR - BL
    ],
    3: [
        frozenset({0, 4, 8}),  # Diagonal TL-MC-BR
        frozenset({2, 4, 6}),  # Diagonal TR-MC-BL
    ],
    4: [
        frozenset({0, 2, 6, 8}),  # Four corners
    ],
    5: [
        frozenset({0, 2, 4, 6, 8}),  # Four corners + center
    ],
    6: [
        frozenset({0, 3, 6, 2, 5, 8}),  # Two vertical columns
        frozenset({0, 1, 2, 6, 7, 8}),  # Two horizontal rows
    ],
}

# Normalized (x, y) coordinates of the 9 canonical 3x3 grid centers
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
    rect[0] = pts[np.argmin(s)]  # Top-left
    rect[2] = pts[np.argmax(s)]  # Bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # Top-right
    rect[3] = pts[np.argmax(diff)]  # Bottom-left
    return rect


def rectify_top_face(crop_bgr):
    """
    Detects the dominant top-face quadrilateral of a die crop and warps it
    into a flat 128x128 canonical square so angled 3D faces align to a 3x3 grid.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None

    h, w = crop_bgr.shape[:2]
    if h < 20 or w < 20:
        return None

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    # Isolate the brightest/most uniform face plane (the top face)
    p75 = float(np.percentile(blurred, 75))
    p25 = float(np.percentile(blurred, 25))
    p50 = float(np.percentile(blurred, 50))
    is_light_die = abs(p75 - p50) <= abs(p25 - p50)

    if is_light_die:
        thresh_val = max(40, p75 - 26.0)
        _, face_mask = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)
    else:
        thresh_val = min(215, p25 + 26.0)
        _, face_mask = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY_INV)

    kernel = cv2.getStructuringElement(cv2.MORPH_CLOSE, (5, 5))
    face_mask = cv2.morphologyEx(face_mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(face_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        area_ratio = cv2.contourArea(largest) / float(w * h)
        if 0.35 <= area_ratio <= 0.96:
            peri = cv2.arcLength(largest, True)
            approx = cv2.approxPolyDP(largest, 0.04 * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                src_pts = _order_quad_points(approx.reshape(4, 2).astype(np.float32))
                dst_pts = np.array(
                    [[0, 0], [RECT_SIZE - 1, 0], [RECT_SIZE - 1, RECT_SIZE - 1], [0, RECT_SIZE - 1]],
                    dtype=np.float32,
                )
                M = cv2.getPerspectiveTransform(src_pts, dst_pts)
                return cv2.warpPerspective(crop_bgr, M, (RECT_SIZE, RECT_SIZE))

    # Fallback: inset 4% border trim + bicubic/area resize
    ix, iy = max(1, int(w * 0.04)), max(1, int(h * 0.04))
    trimmed = crop_bgr[iy : h - iy, ix : w - ix]
    if trimmed.size == 0:
        trimmed = crop_bgr
    return cv2.resize(trimmed, (RECT_SIZE, RECT_SIZE), interpolation=cv2.INTER_AREA)


def extract_rectified_pips(rect_bgr):
    """
    Extracts clean circular pips inside the rectified 128x128 top face using
    multi-threshold consensus (Adaptive + Otsu + CLAHE).
    """
    gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)

    p75 = float(np.percentile(blurred, 75))
    p25 = float(np.percentile(blurred, 25))
    p50 = float(np.percentile(blurred, 50))
    is_light_die = abs(p75 - p50) <= abs(p25 - p50)

    inv_flag = cv2.THRESH_BINARY_INV if is_light_die else cv2.THRESH_BINARY
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(blurred)

    masks = [
        cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, inv_flag, 21, 7),
        cv2.threshold(blurred, 0, 255, inv_flag + cv2.THRESH_OTSU)[1],
        cv2.adaptiveThreshold(clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, inv_flag, 21, 8),
    ]

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    vote_buckets = []

    for mask in masks:
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not 14 <= area <= 260:
                continue
            peri = cv2.arcLength(cnt, True)
            if peri <= 0:
                continue
            circ = 4.0 * np.pi * area / (peri * peri)
            if circ < 0.64:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < 3 or bh < 3 or not (0.55 <= bw / float(bh) <= 1.85):
                continue
            cx = (x + bw * 0.5) / float(RECT_SIZE)
            cy = (y + bh * 0.5) / float(RECT_SIZE)
            if not (0.10 <= cx <= 0.90 and 0.10 <= cy <= 0.90):
                continue

            # Check local pip contrast
            patch = blurred[max(0, y - 4) : min(RECT_SIZE, y + bh + 4), max(0, x - 4) : min(RECT_SIZE, x + bw + 4)]
            pip_core = blurred[y : y + bh, x : x + bw]
            if patch.size == 0 or pip_core.size == 0:
                continue
            contrast = abs(float(np.percentile(patch, 80 if is_light_die else 20)) - float(np.median(pip_core)))
            if contrast < 30.0:
                continue

            matched = False
            for b in vote_buckets:
                if np.hypot(b["cx"] - cx, b["cy"] - cy) < 0.08:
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

    # Keep only pips confirmed by >= 2 threshold methods
    confirmed = [b for b in vote_buckets if b["votes"] >= 2]
    if len(confirmed) >= 2:
        med_area = float(np.median([p["area"] for p in confirmed]))
        confirmed = [p for p in confirmed if 0.45 * med_area <= p["area"] <= 1.90 * med_area]

    return confirmed


def match_canonical_3x3_grid(pips):
    """
    Snaps detected pips onto the 3x3 canonical d6 grid.
    Returns (face_int_or_None, grid_alignment_score, mean_snap_error).
    If ANY pip lands outside the 9 canonical cells or forms a non-d6 pattern,
    returns (None, 0.0, 1.0).
    """
    n = len(pips)
    if not (1 <= n <= 6):
        return None, 0.0, 1.0

    # Auto-center pips within the face so slight crop offsets don't shift grid cells
    pts = np.array([[p["cx"], p["cy"]] for p in pips], dtype=np.float32)
    if n >= 2:
        shift = np.array([0.50, 0.50], dtype=np.float32) - np.mean(pts, axis=0)
        pts = np.clip(pts + shift * 0.65, 0.10, 0.90)

    assigned_cells = set()
    snap_errors = []

    for pt in pts:
        dists = np.linalg.norm(GRID_CENTERS - pt, axis=1)
        nearest_cell = int(np.argmin(dists))
        min_dist = float(dists[nearest_cell])

        # Maximum allowed deviation from canonical 3x3 grid center is 0.135 (17 px on 128x128)
        if min_dist > 0.135 or nearest_cell in assigned_cells:
            return None, 0.0, 1.0

        assigned_cells.add(nearest_cell)
        snap_errors.append(min_dist)

    occupied = frozenset(assigned_cells)
    for face_val, valid_masks in CANONICAL_D6_MASKS.items():
        if occupied in valid_masks:
            mean_err = float(np.mean(snap_errors))
            circ_score = float(np.mean([p["circ"] for p in pips]))
            align_score = float(np.clip((1.0 - mean_err / 0.15) * 0.6 + circ_score * 0.4, 0.0, 1.0))
            return face_val, align_score, mean_err

    return None, 0.0, 1.0


def extract_die_features(rect_bgr, pips=None, snap_err=1.0):
    """
    Builds a 32-dimensional feature vector distinguishing real dice from
    non-dice objects (keyboards, coasters, text, shadows, skin).
    """
    gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lab = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    p10, p25, p50, p75, p90 = np.percentile(gray, [10, 25, 50, 75, 90])
    body_tone = p75 if abs(p75 - p50) <= abs(p25 - p50) else p25
    uniform_ratio = float(np.mean(np.abs(gray - body_tone) <= 26.0))
    contrast_span = float(p90 - p10) / 255.0

    # Color channel uniformity (a* and b* channels in LAB)
    a_std = float(np.std(lab[:, :, 1])) / 64.0
    b_std = float(np.std(lab[:, :, 2])) / 64.0

    # Border ring vs. core uniformity (dice have smooth border margins)
    border_mask = np.ones((RECT_SIZE, RECT_SIZE), dtype=bool)
    border_mask[16 : RECT_SIZE - 16, 16 : RECT_SIZE - 16] = False
    border_uniform = float(np.mean(np.abs(gray[border_mask] - body_tone) <= 30.0))

    # Edge density (dice have very low interior edge density except at pips)
    edges = cv2.Canny(gray.astype(np.uint8), 50, 140)
    edge_density = float(np.mean(edges > 0))

    # 3x3 cell intensity statistics (9 features)
    cell_stds = []
    step = RECT_SIZE // 3
    for r in range(3):
        for c in range(3):
            patch = gray[r * step : (r + 1) * step, c * step : (c + 1) * step]
            cell_stds.append(float(np.std(patch)) / 64.0)

    # Hu moments of thresholded mask (7 features)
    _, bin_mask = cv2.threshold(gray.astype(np.uint8), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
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
    """
    Calibrated ML classifier (ExtraTrees) that separates true dice crops from
    hard-negative background patches. Auto-bootstraps on first run if no saved
    model exists yet.
    """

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
        img = np.full((RECT_SIZE, RECT_SIZE, 3), rng.integers(195, 245), dtype=np.uint8)
        # Add subtle lighting gradient
        grad = np.linspace(-14, 14, RECT_SIZE, dtype=np.float32)[None, :, None]
        img = np.clip(img.astype(np.float32) + grad, 0, 255).astype(np.uint8)

        if is_positive:
            masks = CANONICAL_D6_MASKS[face_val]
            chosen = masks[int(rng.integers(0, len(masks)))]
            pip_r = int(rng.integers(7, 11))
            pip_col = int(rng.integers(15, 55))
            jitter = rng.normal(0.0, 0.018, size=(len(chosen), 2))
            for idx, cell_id in enumerate(chosen):
                cx = int((GRID_CENTERS[cell_id][0] + jitter[idx, 0]) * RECT_SIZE)
                cy = int((GRID_CENTERS[cell_id][1] + jitter[idx, 1]) * RECT_SIZE)
                cv2.circle(img, (cx, cy), pip_r, (pip_col, pip_col, pip_col), -1, lineType=cv2.LINE_AA)
            # Invert half the samples to cover dark dice with white pips
            if rng.random() < 0.45:
                img = 255 - img
        else:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Textured clutter / keyboard / text lines
                for _ in range(int(rng.integers(8, 22))):
                    x1, y1 = int(rng.integers(5, 110)), int(rng.integers(5, 110))
                    cv2.rectangle(img, (x1, y1), (x1 + 14, y1 + 8), (30, 30, 30), -1)
            elif mode == 1:
                # Random non-canonical dot positions (off-grid blemishes)
                for _ in range(int(rng.integers(2, 8))):
                    cx, cy = int(rng.integers(16, 112)), int(rng.integers(16, 112))
                    cv2.circle(img, (cx, cy), int(rng.integers(4, 13)), (25, 25, 25), -1)
            elif mode == 2:
                # Flat blank surface (wall/paper/desk with no pips)
                pass
            else:
                # Strong diagonal shadow / edge
                cv2.line(img, (0, 20), (128, 110), (40, 40, 40), 18)

        noise = rng.normal(0, 4.0, size=img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return img

    def _bootstrap_and_save(self):
        rng = np.random.default_rng(2026)
        X, y = [], []

        for _ in range(360):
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

        clf = ExtraTreesClassifier(n_estimators=80, max_depth=10, random_state=42)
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

        # Deterministic fallback score if scikit-learn is unavailable
        uniform_ratio = feats[0]
        border_uniform = feats[4]
        mean_circ = feats[7]
        if uniform_ratio < 0.60 or border_uniform < 0.65 or mean_circ < 0.64 or snap_err > 0.135:
            return 0.0
        return float(np.clip(0.45 * uniform_ratio + 0.30 * mean_circ + 0.25 * (1.0 - snap_err / 0.15), 0.0, 1.0))


_GATE_CLASSIFIER = None


def get_die_gate_classifier():
    global _GATE_CLASSIFIER
    if _GATE_CLASSIFIER is None:
        _GATE_CLASSIFIER = DieGateClassifier()
    return _GATE_CLASSIFIER


def verify_and_classify_die(crop_bgr, min_die_prob=0.82):
    """
    End-to-end senior-ML verifier:
    1. Perspective-rectifies top face to 128x128
    2. Extracts multi-threshold circular pips
    3. Snaps pips to exact 3x3 canonical d6 bitmasks (rejects any non-d6 pattern)
    4. Scores 32-D visual feature vector with calibrated DieGateClassifier
    Returns (is_die: bool, face_int_or_None, confidence: float).
    """
    rect = rectify_top_face(crop_bgr)
    if rect is None:
        return False, None, 0.0

    pips = extract_rectified_pips(rect)
    face_val, align_score, snap_err = match_canonical_3x3_grid(pips)
    if face_val is None:
        return False, None, 0.0

    gate = get_die_gate_classifier()
    die_prob = gate.predict_die_probability(rect, pips, snap_err)
    if die_prob < min_die_prob:
        return False, None, round(die_prob, 3)

    final_conf = round(0.55 * die_prob + 0.45 * align_score, 3)
    return True, int(face_val), final_conf