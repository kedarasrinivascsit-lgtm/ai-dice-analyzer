from collections import Counter, deque
import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


def _compute_iou(box_a, box_b):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ix1 = max(ax, bx)
    iy1 = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / max(float(union), 1.0)


class DiceTracker:
    """
    Multi-die tracker with optimal Hungarian data association, motion stability
    gating, multi-frame consensus locking, and common-pip grouping.
    """

    def __init__(self, max_distance=95.0, max_missing=8, min_stable_frames=2, consensus_window=9):
        self.max_distance = float(max_distance)
        self.max_missing = int(max_missing)
        self.min_stable_frames = int(min_stable_frames)
        self.consensus_window = int(consensus_window)
        self.next_id = 1
        self.tracks = {}

    def reset(self):
        self.next_id = 1
        self.tracks.clear()

    def _create_track(self, box):
        x, y, w, h = [int(v) for v in box]
        cx = x + w * 0.5
        cy = y + h * 0.5
        tid = self.next_id
        self.next_id += 1
        self.tracks[tid] = {
            "id": tid,
            "box": (x, y, w, h),
            "center": (cx, cy),
            "velocity": (0.0, 0.0),
            "missing": 0,
            "hits": 1,
            "stable_frames": 1,
            "is_moving": False,
            "face_history": deque(maxlen=self.consensus_window),
            "conf_history": deque(maxlen=self.consensus_window),
            "locked_face": None,
            "confidence": 0.0,
            "status": "UNCERTAIN",
        }
        return tid

    def update(self, detections):
        """
        Associates detected (x, y, w, h) boxes to existing tracks using optimal
        Hungarian assignment over combined normalized distance and IoU cost.
        """
        detections = [tuple(int(v) for v in box[:4]) for box in (detections or [])]

        if not self.tracks:
            for box in detections:
                self._create_track(box)
            return self.tracks

        if not detections:
            for tid in list(self.tracks.keys()):
                self.tracks[tid]["missing"] += 1
                if self.tracks[tid]["missing"] > self.max_missing:
                    del self.tracks[tid]
            return self.tracks

        track_ids = list(self.tracks.keys())
        num_t = len(track_ids)
        num_d = len(detections)

        cost_matrix = np.full((num_t, num_d), 1e6, dtype=np.float32)

        for r, tid in enumerate(track_ids):
            t = self.tracks[tid]
            vx, vy = t["velocity"]
            pred_cx = t["center"][0] + vx * 0.5
            pred_cy = t["center"][1] + vy * 0.5
            tw, th = t["box"][2], t["box"][3]
            adaptive_gate = max(self.max_distance, max(tw, th) * 1.45)

            for c, det in enumerate(detections):
                dx, dy, dw, dh = det
                dcx = dx + dw * 0.5
                dcy = dy + dh * 0.5
                dist = float(np.hypot(dcx - pred_cx, dcy - pred_cy))
                iou = _compute_iou(t["box"], det)

                if dist <= adaptive_gate or iou >= 0.25:
                    norm_dist = dist / max(adaptive_gate, 1.0)
                    cost_matrix[r, c] = 0.65 * norm_dist + 0.35 * (1.0 - iou)

        matched_t = set()
        matched_d = set()

        if SCIPY_AVAILABLE:
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] < 1.25:
                    matched_t.add(r)
                    matched_d.add(c)
                    self._apply_match(track_ids[r], detections[c])
        else:
            pairs = [
                (cost_matrix[r, c], r, c)
                for r in range(num_t)
                for c in range(num_d)
                if cost_matrix[r, c] < 1.25
            ]
            pairs.sort(key=lambda item: item[0])
            for _, r, c in pairs:
                if r not in matched_t and c not in matched_d:
                    matched_t.add(r)
                    matched_d.add(c)
                    self._apply_match(track_ids[r], detections[c])

        for r, tid in enumerate(track_ids):
            if r not in matched_t:
                self.tracks[tid]["missing"] += 1
                if self.tracks[tid]["missing"] > self.max_missing:
                    del self.tracks[tid]

        for c, det in enumerate(detections):
            if c not in matched_d:
                self._create_track(det)

        return self.tracks

    def _apply_match(self, tid, det_box):
        t = self.tracks[tid]
        dx, dy, dw, dh = det_box
        new_cx = dx + dw * 0.5
        new_cy = dy + dh * 0.5
        old_cx, old_cy = t["center"]

        shift = float(np.hypot(new_cx - old_cx, new_cy - old_cy))
        t["velocity"] = (new_cx - old_cx, new_cy - old_cy)

        # Smooth stationary boxes to prevent jitter; respond fast when moving
        alpha = 0.35 if shift < 5.0 else 0.75
        bx, by, bw, bh = t["box"]
        sm_box = (
            int(round(bx * (1.0 - alpha) + dx * alpha)),
            int(round(by * (1.0 - alpha) + dy * alpha)),
            int(round(bw * (1.0 - alpha) + dw * alpha)),
            int(round(bh * (1.0 - alpha) + dh * alpha)),
        )

        t["box"] = sm_box
        t["center"] = (sm_box[0] + sm_box[2] * 0.5, sm_box[1] + sm_box[3] * 0.5)
        t["missing"] = 0
        t["hits"] += 1

        # Reopen recognition if the die was rolled or moved significantly
        move_thresh = max(14.0, max(dw, dh) * 0.35)
        if shift > move_thresh:
            t["is_moving"] = True
            t["stable_frames"] = 0
            t["face_history"].clear()
            t["conf_history"].clear()
            t["locked_face"] = None
            t["confidence"] = 0.0
            t["status"] = "STABILIZING"
        else:
            t["is_moving"] = False
            t["stable_frames"] += 1

    def record_face(self, tid, face, confidence=0.80):
        """
        Records a single-frame pip prediction for track `tid` and promotes
        the track to VERIFIED once multi-frame consensus is reached.
        Returns the confirmed face int (or None if still uncertain/stabilizing).
        """
        if tid not in self.tracks:
            return face

        t = self.tracks[tid]
        if t["is_moving"] or t["stable_frames"] < self.min_stable_frames:
            t["status"] = "STABILIZING"
            return t["locked_face"]

        if face is None or not (1 <= int(face) <= 6):
            if t["locked_face"] is None:
                t["status"] = "UNCERTAIN"
            return t["locked_face"]

        face_int = int(face)
        conf_val = float(confidence)
        t["face_history"].append(face_int)
        t["conf_history"].append(conf_val)

        # Confidence-weighted voting across consecutive stable frames
        weighted_votes = {}
        counts = Counter(t["face_history"])
        for f_val, c_val in zip(t["face_history"], t["conf_history"]):
            weighted_votes[f_val] = weighted_votes.get(f_val, 0.0) + c_val

        best_face = max(weighted_votes.items(), key=lambda item: item[1])[0]
        agree_count = counts[best_face]
        total_obs = len(t["face_history"])
        mean_conf = float(np.mean([c for f, c in zip(t["face_history"], t["conf_history"]) if f == best_face]))

        # Confirm once >= 2 stable observations agree (or >= 1 high-confidence snapshot)
        if agree_count >= 2 or (total_obs == 1 and mean_conf >= 0.72):
            t["locked_face"] = best_face
            t["confidence"] = round(mean_conf, 3)
            t["status"] = "VERIFIED"
        else:
            t["status"] = "UNCERTAIN"

        return t["locked_face"]

    def get_summary(self):
        """
        Returns structured individual results and Common-Dice Groups for all
        active tracks, separating VERIFIED dice from UNCERTAIN dice.
        """
        active = [t for t in self.tracks.values() if t["missing"] <= 2]
        active.sort(key=lambda item: item["id"])

        verified = [t for t in active if t["status"] == "VERIFIED" and t["locked_face"] is not None]
        uncertain = [t for t in active if t["status"] != "VERIFIED" or t["locked_face"] is None]

        groups_map = {}
        for t in verified:
            pip_val = int(t["locked_face"])
            groups_map.setdefault(pip_val, []).append(int(t["id"]))

        common_groups = [
            {
                "pip_count": pip_val,
                "die_ids": sorted(die_ids),
                "total_matching": len(die_ids),
            }
            for pip_val, die_ids in sorted(groups_map.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ]

        return {
            "total_detected": len(active),
            "total_verified": len(verified),
            "total_uncertain": len(uncertain),
            "individual_dice": [
                {
                    "id": int(t["id"]),
                    "pip_count": t["locked_face"],
                    "confidence": t["confidence"],
                    "status": t["status"],
                    "box": t["box"],
                }
                for t in active
            ],
            "common_groups": common_groups,
        }