import cv2
import numpy as np

from src.dice_detection.die_classifier import CANONICAL_D6_MASKS, GRID_CENTERS
from src.dice_detection.live_detector import detect_dice_in_frame
from src.dice_detection.face_recognizer import recognize_face
from src.dice_detection.live_tracker import DiceTracker


def _draw_die(canvas, cx, cy, size, face_val, angle_deg=0.0, is_blue=True):
    patch = np.zeros((size * 2, size * 2, 3), dtype=np.uint8)
    mask = np.zeros((size * 2, size * 2), dtype=np.uint8)
    half = size // 2
    x0, y0 = size - half, size - half

    body_col = (195, 75, 25) if is_blue else (238, 238, 238)
    pip_col = (245, 245, 245) if is_blue else (25, 25, 25)

    cv2.rectangle(patch, (x0, y0), (x0 + size, y0 + size), body_col, -1)
    cv2.rectangle(mask, (x0, y0), (x0 + size, y0 + size), 255, -1)

    pip_r = max(3, int(round(size * 0.075)))
    for cell in CANONICAL_D6_MASKS[face_val][0]:
        px = x0 + int(GRID_CENTERS[cell][0] * size)
        py = y0 + int(GRID_CENTERS[cell][1] * size)
        cv2.circle(patch, (px, py), pip_r, pip_col, -1, lineType=cv2.LINE_AA)

    if abs(angle_deg) > 0.1:
        M = cv2.getRotationMatrix2D((size, size), angle_deg, 1.0)
        patch = cv2.warpAffine(patch, M, (size * 2, size * 2), flags=cv2.INTER_LINEAR)
        mask = cv2.warpAffine(mask, M, (size * 2, size * 2), flags=cv2.INTER_NEAREST)

    y_start = max(0, cy - size)
    y_end = min(canvas.shape[0], cy + size)
    x_start = max(0, cx - size)
    x_end = min(canvas.shape[1], cx + size)

    py0 = y_start - (cy - size)
    py1 = py0 + (y_end - y_start)
    px0 = x_start - (cx - size)
    px1 = px0 + (x_end - x_start)

    roi = canvas[y_start:y_end, x_start:x_end]
    m_crop = mask[py0:py1, px0:px1] > 0
    roi[m_crop] = patch[py0:py1, px0:px1][m_crop]


def _run_frames(scene, num_frames=3):
    """Mirrors app.py's exact pipeline: detect proposals -> verify die face -> track -> record."""
    h, w = scene.shape[:2]
    tracker = DiceTracker(min_stable_frames=1, consensus_window=6)
    for _ in range(num_frames):
        raw_boxes = detect_dice_in_frame(scene)
        verified_boxes = []
        for bx, by, bw, bh in raw_boxes:
            x1, y1 = max(0, bx), max(0, by)
            x2, y2 = min(w, bx + bw), min(h, by + bh)
            if x2 - x1 < 14 or y2 - y1 < 14:
                continue
            res = recognize_face(scene[y1:y2, x1:x2])
            if res["status"] == "VALIDATED" and res["face"] is not None:
                verified_boxes.append((bx, by, bw, bh))

        tracker.update(verified_boxes)
        for tid, tinfo in tracker.tracks.items():
            if tinfo["missing"] > 0:
                continue
            x, y, bw, bh = tinfo["box"]
            res = recognize_face(scene[y : y + bh, x : x + bw])
            tracker.record_face(tid, res["face"], res["confidence"])
    return tracker


def test_counts_1_to_10_and_grouping():
    # 1. Ten dice simultaneous test (4x3, 3x5, 2x2, 1x6) + non-die clutter
    scene = np.full((720, 960, 3), 222, np.uint8)
    specs = [
        (120, 120, 3, 0.0), (300, 120, 5, 18.0), (480, 120, 3, -22.0), (660, 120, 2, 0.0), (840, 120, 5, 12.0),
        (120, 360, 3, -15.0), (300, 360, 6, 0.0), (480, 360, 5, 25.0), (660, 360, 3, 0.0), (840, 360, 2, -18.0),
    ]
    for cx, cy, fval, ang in specs:
        _draw_die(scene, cx, cy, size=88, face_val=fval, angle_deg=ang, is_blue=True)

    # Non-die clutter (coins, bars, off-grid dots)
    cv2.circle(scene, (200, 580), 34, (140, 140, 140), -1)
    cv2.rectangle(scene, (400, 540), (540, 610), (60, 60, 60), -1)
    cv2.circle(scene, (420, 560), 6, (240, 240, 240), -1)
    cv2.circle(scene, (510, 595), 6, (240, 240, 240), -1)

    tracker = _run_frames(scene, num_frames=3)
    summary = tracker.get_summary()

    assert summary["total_detected"] == 10, f"Expected 10 detected, got {summary['total_detected']}"
    assert summary["total_verified"] == 10, f"Expected 10 verified, got {summary['total_verified']}"

    by_pip = {g["pip_count"]: g["total_matching"] for g in summary["common_groups"]}
    assert by_pip == {3: 4, 5: 3, 2: 2, 6: 1}, f"Unexpected groups: {by_pip}"

    # 2. Simulate re-roll (5 dice shifted and changed to identical face 4; other 5 removed)
    reroll = np.full((720, 960, 3), 222, np.uint8)
    for cx, cy, _, _ in specs[:5]:
        _draw_die(reroll, cx + 45, cy + 40, size=88, face_val=4, angle_deg=10.0, is_blue=True)

    # Run 6 frames so removed dice exceed missing <= 3 threshold and age out cleanly
    for _ in range(6):
        raw_boxes = detect_dice_in_frame(reroll)
        verified_boxes = [
            b for b in raw_boxes
            if recognize_face(reroll[b[1] : b[1] + b[3], b[0] : b[0] + b[2]])["status"] == "VALIDATED"
        ]
        tracker.update(verified_boxes)
        for tid, tinfo in tracker.tracks.items():
            if tinfo["missing"] > 0:
                continue
            x, y, bw, bh = tinfo["box"]
            res = recognize_face(reroll[y : y + bh, x : x + bw])
            tracker.record_face(tid, res["face"], res["confidence"])

    reroll_summary = tracker.get_summary()
    assert reroll_summary["total_verified"] == 5, f"Expected 5 on reroll, got {reroll_summary}"
    assert reroll_summary["common_groups"][0]["pip_count"] == 4
    assert reroll_summary["common_groups"][0]["total_matching"] == 5
    print("ALL PHASE 3-8 TESTS PASSED:", summary["common_groups"], "-> Reroll:", reroll_summary["common_groups"])


def test_blue_dice_in_dark_metallic_container():
    scene = np.full((480, 640, 3), (18, 20, 24), np.uint8)
    cv2.ellipse(scene, (320, 240), (278, 205), 0, 0, 360, (112, 118, 124), -1)
    cv2.ellipse(scene, (320, 240), (250, 178), 0, 0, 360, (31, 34, 39), -1)
    cv2.ellipse(scene, (320, 240), (263, 192), 0, 205, 335, (154, 160, 166), 5)
    _draw_die(scene, 250, 240, size=72, face_val=6, angle_deg=8.0, is_blue=True)
    _draw_die(scene, 390, 240, size=72, face_val=3, angle_deg=-11.0, is_blue=True)

    tracker = _run_frames(scene, num_frames=3)
    summary = tracker.get_summary()
    by_pip = {g["pip_count"]: g["total_matching"] for g in summary["common_groups"]}

    assert summary["total_verified"] == 2, f"Expected two verified dice, got {summary}"
    assert by_pip == {3: 1, 6: 1}, f"Unexpected container-scene pip groups: {by_pip}"

    original_faces = {
        die["id"]: die["pip_count"] for die in summary["individual_dice"]
    }
    original_boxes = [die["box"] for die in summary["individual_dice"]]
    tracker.update([], scene_occluded=True)
    assert {
        die_id: track["locked_face"] for die_id, track in tracker.tracks.items()
    } == original_faces
    tracker.update(original_boxes)
    resumed = tracker.get_summary()
    assert resumed["total_verified"] == 2, f"Occlusion lost verified tracks: {resumed}"
    assert {
        die["id"]: die["pip_count"] for die in resumed["individual_dice"]
    } == original_faces
    print("METALLIC CONTAINER TEST PASSED:", by_pip)


if __name__ == "__main__":
    test_counts_1_to_10_and_grouping()
    test_blue_dice_in_dark_metallic_container()
