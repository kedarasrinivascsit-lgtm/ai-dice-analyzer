import math
from collections import Counter, deque


class DiceTracker:
    def __init__(self, max_distance=80, max_missing=10, vote_window=7):
        self.next_id = 1
        self.tracks = {}
        self.max_distance = max_distance
        self.max_missing = max_missing
        self.vote_window = vote_window

    @staticmethod
    def calculate_iou(box_a, box_b):
        ax, ay, aw, ah = box_a
        bx, by, bw, bh = box_b

        x1 = max(ax, bx)
        y1 = max(ay, by)
        x2 = min(ax + aw, bx + bw)
        y2 = min(ay + ah, by + bh)

        intersection_width = max(0, x2 - x1)
        intersection_height = max(0, y2 - y1)
        intersection = intersection_width * intersection_height

        area_a = aw * ah
        area_b = bw * bh
        union = area_a + area_b - intersection

        if union <= 0:
            return 0.0

        return intersection / union

    def update(self, detections):
        updated_tracks = {}
        track_ids = list(self.tracks.keys())
        detection_list = []

        for detection in detections:
            x, y, w, h = map(int, detection)
            center = (x + w // 2, y + h // 2)
            detection_list.append({
                "bbox": (x, y, w, h),
                "center": center,
            })

        possible_matches = []
        for detection_index, detection in enumerate(detection_list):
            dx, dy = detection["center"]
            detection_box = detection["bbox"]

            for track_id in track_ids:
                if track_id in updated_tracks:
                    continue

                track = self.tracks[track_id]
                tx, ty = track["center"]
                distance = math.hypot(dx - tx, dy - ty)
                if distance > self.max_distance:
                    continue

                iou = self.calculate_iou(detection_box, track["bbox"])
                cost = (distance / max(self.max_distance, 1)) + (1.0 - iou) * 0.35
                possible_matches.append((cost, detection_index, track_id))

        possible_matches.sort(key=lambda item: item[0])

        assigned_detections = set()
        assigned_tracks = set()

        for cost, detection_index, track_id in possible_matches:
            if detection_index in assigned_detections or track_id in assigned_tracks:
                continue

            detection = detection_list[detection_index]
            prev_track = self.tracks[track_id]
            face_history = prev_track.get("face_history", deque(maxlen=self.vote_window))

            # Clear face vote history if die moved abruptly (rolled again)
            prev_cx, prev_cy = prev_track["center"]
            new_cx, new_cy = detection["center"]
            if math.hypot(new_cx - prev_cx, new_cy - prev_cy) > max(18, detection["bbox"][2] * 0.45):
                face_history.clear()

            updated_tracks[track_id] = {
                "center": detection["center"],
                "bbox": detection["bbox"],
                "missing": 0,
                "face_history": face_history,
            }
            assigned_detections.add(detection_index)
            assigned_tracks.add(track_id)

        for detection_index, detection in enumerate(detection_list):
            if detection_index in assigned_detections:
                continue

            track_id = self.next_id
            self.next_id += 1
            updated_tracks[track_id] = {
                "center": detection["center"],
                "bbox": detection["bbox"],
                "missing": 0,
                "face_history": deque(maxlen=self.vote_window),
            }

        for track_id, track in self.tracks.items():
            if track_id in assigned_tracks or track_id in updated_tracks:
                continue

            track["missing"] += 1
            if track["missing"] <= self.max_missing:
                updated_tracks[track_id] = track

        self.tracks = updated_tracks
        return self.tracks

    def record_face(self, track_id, face):
        """Records a recognized face for track_id and returns the majority-voted face."""
        if track_id not in self.tracks or face is None:
            return face

        history = self.tracks[track_id].setdefault(
            "face_history", deque(maxlen=self.vote_window)
        )
        history.append(int(face))
        counts = Counter(history)
        return counts.most_common(1)[0][0]