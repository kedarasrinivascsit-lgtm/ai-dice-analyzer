import math
from collections import Counter
import cv2
import numpy as np


# Standard right-handed die face normals in local die coordinates:
# +Z = 1, -Z = 6, +Y = 2, -Y = 5, +X = 3, -X = 4
FACE_LOCAL_NORMALS = {
    1: np.array([0.0, 0.0, 1.0]),
    6: np.array([0.0, 0.0, -1.0]),
    2: np.array([0.0, 1.0, 0.0]),
    5: np.array([0.0, -1.0, 0.0]),
    3: np.array([1.0, 0.0, 0.0]),
    4: np.array([-1.0, 0.0, 0.0]),
}

# Initial 3x3 rotation matrix so `initial_top_face` points along world +Z
INITIAL_FACE_ROTATION = {
    1: np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float),
    6: np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=float),
    2: np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float),
    5: np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float),
    3: np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=float),
    4: np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float),
}


def _rodrigues_step(rot_mat, omega, dt):
    """Advances a 3x3 rotation matrix by angular velocity vector `omega` over `dt`."""
    speed = float(np.linalg.norm(omega))
    if speed < 1e-8:
        return rot_mat
    axis = omega / speed
    angle = speed * dt
    kx, ky, kz = axis
    K = np.array([
        [0.0, -kz, ky],
        [kz, 0.0, -kx],
        [-ky, kx, 0.0],
    ])
    delta_R = np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)
    updated = delta_R @ rot_mat
    u, _, vt = np.linalg.svd(updated)
    return u @ vt


class CupMotionTracker:
    """
    Tracks an opaque dice cup in 3D space (meters) from a mobile camera
    1-2 feet (30-60 cm) away using HSV color/edge segmentation + known cup width.
    """

    def __init__(self, cup_diameter_m=0.085, focal_length_px=650.0):
        self.cup_diameter_m = cup_diameter_m
        self.focal_length_px = focal_length_px
        self.trajectory = []
        self.reference_hsv = None

    def calibrate_cup_color(self, frame, roi_box):
        """Learns the cup's dominant HSV color from a user-selected ROI box."""
        x, y, w, h = roi_box
        crop = frame[max(0, y):y + h, max(0, x):x + w]
        if crop.size == 0:
            return
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        self.reference_hsv = np.median(hsv.reshape(-1, 3), axis=0)

    def track_frame(self, frame, timestamp_s):
        """Detects the opaque cup in `frame` and estimates 3D (x, y, z) in meters."""
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        if self.reference_hsv is not None:
            hue, sat, val = self.reference_hsv
            lower = np.array([max(0, hue - 18), max(30, sat - 70), max(30, val - 70)], dtype=np.uint8)
            upper = np.array([min(179, hue + 18), 255, 255], dtype=np.uint8)
            mask = cv2.inRange(hsv, lower, upper)
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (7, 7), 0)
            _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        cup_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cup_contour) < (w * h * 0.015):
            return None

        rect = cv2.minAreaRect(cup_contour)
        (cx, cy), (rw, rh), angle = rect
        apparent_width_px = max(min(rw, rh), 20.0)

        z_m = (self.cup_diameter_m * self.focal_length_px) / apparent_width_px
        x_m = ((cx - w / 2.0) * z_m) / self.focal_length_px
        y_m = ((h / 2.0 - cy) * z_m) / self.focal_length_px

        tilt_deg = angle if rw < rh else angle + 90.0
        tilt_rad = math.radians(np.clip(tilt_deg, -45.0, 45.0))

        pose = {
            "t": float(timestamp_s),
            "pos": (float(x_m), float(z_m), max(0.045, float(y_m + 0.15))),
            "tilt": float(tilt_rad),
            "bbox": cv2.boundingRect(cup_contour),
        }
        self.trajectory.append(pose)
        return pose


def _read_top_face(rot_mat):
    """Returns the die face (1-6) whose world normal aligns closest with +Z."""
    best_face = 1
    best_z = -2.0
    for face, local_normal in FACE_LOCAL_NORMALS.items():
        world_normal = rot_mat @ local_normal
        if world_normal[2] > best_z:
            best_z = world_normal[2]
            best_face = face
    return best_face


def _resolve_die_collisions(positions, velocities, omegas, die_size_m, restitution, friction, inv_r_sq):
    """Resolves pairwise 3D elastic + frictional collisions between multiple dice."""
    n = len(positions)
    if n < 2:
        return

    min_sep = die_size_m * 1.12
    for i in range(n):
        for j in range(i + 1, n):
            delta = positions[j] - positions[i]
            dist = float(np.linalg.norm(delta))
            if dist < min_sep:
                normal = delta / max(dist, 1e-8) if dist > 1e-8 else np.array([1.0, 0.0, 0.0])
                overlap = (min_sep - dist) * 0.5
                positions[i] -= normal * overlap
                positions[j] += normal * overlap

                rel_v = velocities[j] - velocities[i]
                vn = float(np.dot(rel_v, normal))
                if vn < 0:
                    impulse_n = -(1.0 + restitution) * vn * 0.5
                    velocities[i] -= impulse_n * normal
                    velocities[j] += impulse_n * normal

                    # Tangential friction transfers angular spin between colliding dice
                    tangent_v = rel_v - vn * normal
                    t_speed = float(np.linalg.norm(tangent_v))
                    if t_speed > 1e-6:
                        t_dir = tangent_v / t_speed
                        spin_delta = np.cross(normal * (die_size_m * 0.5), t_dir * (t_speed * friction * 0.5))
                        omegas[i] += spin_delta * inv_r_sq
                        omegas[j] -= spin_delta * inv_r_sq


def simulate_multi_dice_roll(
    trajectory,
    initial_top_faces=None,
    die_size_m=0.016,
    cup_inner_radius=0.042,
    cup_height=0.095,
    restitution=0.45,
    friction=0.35,
    noise_std_m=0.002,
    rng=None,
):
    """
    Pure-NumPy 3D rigid-body physics rollout for 1 to 6 dice inside a moving
    cylindrical cup, including die-to-die collisions and spin transfer.
    """
    if rng is None:
        rng = np.random.default_rng()

    if initial_top_faces is None or len(initial_top_faces) == 0:
        faces = [1]
    elif isinstance(initial_top_faces, int):
        faces = [initial_top_faces]
    else:
        faces = [int(f) for f in initial_top_faces[:6]]

    num_dice = len(faces)
    half = die_size_m / 2.0
    inv_r_sq = 6.0 / (die_size_m ** 2)

    start_x, start_y, _ = trajectory[0]["pos"] if trajectory else (0.0, 0.0, 0.05)

    # Spawn 1 to 6 dice in a non-overlapping ring inside the cup base
    positions = []
    velocities = []
    omegas = []
    rot_mats = []

    spawn_radius = 0.0 if num_dice == 1 else min(cup_inner_radius * 0.52, die_size_m * 1.15)
    for idx, face in enumerate(faces):
        angle = (2.0 * math.pi * idx) / max(1, num_dice)
        px = start_x + spawn_radius * math.cos(angle)
        py = start_y + spawn_radius * math.sin(angle)
        positions.append(np.array([px, py, half + 0.001], dtype=float))
        velocities.append(np.zeros(3, dtype=float))
        omegas.append(np.zeros(3, dtype=float))
        rot_mats.append(INITIAL_FACE_ROTATION.get(face, np.eye(3)).copy())

    dt = 1.0 / 240.0
    gravity = np.array([0.0, 0.0, -9.81])
    max_r = max(0.012, cup_inner_radius - half)

    if len(trajectory) >= 2:
        waypoints = [
            np.array(pt["pos"], dtype=float) + rng.normal(0.0, noise_std_m, size=3)
            for pt in trajectory
        ]

        for idx in range(len(trajectory) - 1):
            p0 = trajectory[idx]
            p1 = trajectory[idx + 1]
            seg_dt = max(1.0 / 120.0, min(0.1, p1["t"] - p0["t"]))
            substeps = max(1, int(round(seg_dt * 240.0)))

            c0 = waypoints[idx]
            c1 = waypoints[idx + 1]
            cup_vel = (c1 - c0) / seg_dt

            for s in range(1, substeps + 1):
                alpha = s / float(substeps)
                cup_pos = (1.0 - alpha) * c0 + alpha * c1
                cup_pos[2] = max(cup_height / 2.0, cup_pos[2])
                cup_top_z = cup_pos[2] + cup_height / 2.0 - half

                for i in range(num_dice):
                    velocities[i] += gravity * dt
                    positions[i] += velocities[i] * dt
                    rot_mats[i] = _rodrigues_step(rot_mats[i], omegas[i], dt)

                    # 1. Table floor collision
                    if positions[i][2] < half:
                        positions[i][2] = half
                        if velocities[i][2] < 0:
                            impact_n = -velocities[i][2]
                            velocities[i][2] = restitution * impact_n
                            tangential_v = np.array([velocities[i][0], velocities[i][1], 0.0])
                            velocities[i][:2] *= max(0.0, 1.0 - friction * 0.25)
                            torque_impulse = np.cross(np.array([0.0, 0.0, -half]), -tangential_v * friction)
                            omegas[i] += torque_impulse * inv_r_sq

                    # 2. Cup ceiling collision
                    if positions[i][2] > cup_top_z:
                        positions[i][2] = cup_top_z
                        rel_vz = velocities[i][2] - cup_vel[2]
                        if rel_vz > 0:
                            velocities[i][2] = cup_vel[2] - restitution * rel_vz

                    # 3. Cylindrical cup inner-wall collision
                    rel_xy = positions[i][:2] - cup_pos[:2]
                    dist_xy = float(np.linalg.norm(rel_xy))
                    if dist_xy > max_r:
                        normal_xy = rel_xy / max(dist_xy, 1e-8)
                        positions[i][:2] = cup_pos[:2] + normal_xy * max_r

                        rel_v_xy = velocities[i][:2] - cup_vel[:2]
                        vn = float(np.dot(rel_v_xy, normal_xy))
                        if vn > 0:
                            velocities[i][:2] -= (1.0 + restitution) * vn * normal_xy
                            tangent_xy = np.array([-normal_xy[1], normal_xy[0]])
                            vt = float(np.dot(rel_v_xy, tangent_xy))
                            spin_impulse = np.cross(
                                np.array([normal_xy[0] * half, normal_xy[1] * half, 0.0]),
                                np.array([-tangent_xy[0] * vt * friction, -tangent_xy[1] * vt * friction, 0.0]),
                            )
                            omegas[i] += spin_impulse * inv_r_sq

                    omegas[i] *= 0.992

                # 4. Pairwise die-to-die collisions inside the cup
                _resolve_die_collisions(
                    positions, velocities, omegas, die_size_m, restitution, friction, inv_r_sq
                )

    # Settle phase (0.75s)
    for _ in range(180):
        for i in range(num_dice):
            velocities[i] += gravity * dt
            positions[i] += velocities[i] * dt
            rot_mats[i] = _rodrigues_step(rot_mats[i], omegas[i], dt)

            if positions[i][2] <= half:
                positions[i][2] = half
                if velocities[i][2] < 0:
                    velocities[i][2] = -restitution * velocities[i][2] * 0.5
                velocities[i][:2] *= 0.85
                omegas[i] *= 0.88

                top_face = _read_top_face(rot_mats[i])
                world_up_face = rot_mats[i] @ FACE_LOCAL_NORMALS[top_face]
                tilt_axis = np.cross(world_up_face, np.array([0.0, 0.0, 1.0]))
                omegas[i] += tilt_axis * 35.0 * dt

        _resolve_die_collisions(
            positions, velocities, omegas, die_size_m, restitution * 0.5, friction, inv_r_sq
        )

    return [_read_top_face(rm) for rm in rot_mats]


def predict_roll_from_trajectory(trajectory, initial_top_faces=None, num_simulations=40):
    """
    Runs a Monte Carlo ensemble of `num_simulations` rigid-body rollouts for 1 to 6 dice
    and returns:
      - predicted_faces: most probable sorted face combination
      - common_pip_face: single most common pip count (1-6) across all simulated dice
      - pip_distribution: percentage share of each pip value (1-6)
      - predicted_sum: most probable total pip sum
      - sum_distribution: top total sum probabilities
    """
    if initial_top_faces is None or len(initial_top_faces) == 0:
        faces = [1]
    elif isinstance(initial_top_faces, int):
        faces = [initial_top_faces]
    else:
        faces = [int(f) for f in initial_top_faces[:6]]

    num_dice = len(faces)

    if len(trajectory) < 2:
        sorted_init = sorted(faces)
        pip_counts = Counter(sorted_init)
        pip_dist = {
            f: round((pip_counts.get(f, 0) / num_dice) * 100.0, 1)
            for f in range(1, 7)
            if pip_counts.get(f, 0) > 0
        }
        common_pip = max(pip_counts.items(), key=lambda x: (x[1], x[0]))[0]
        return {
            "dice_count": num_dice,
            "predicted_faces": sorted_init,
            "combo_confidence_pct": 100.0,
            "common_pip_face": common_pip,
            "pip_distribution": pip_dist,
            "predicted_sum": sum(sorted_init),
            "sum_confidence_pct": 100.0,
            "simulations": 0,
        }

    rng = np.random.default_rng(42)
    combo_counter = Counter()
    all_pips_counter = Counter()
    sum_counter = Counter()

    for _ in range(num_simulations):
        outcome = sorted(
            simulate_multi_dice_roll(
                trajectory=trajectory,
                initial_top_faces=faces,
                rng=rng,
            )
        )
        combo_counter[tuple(outcome)] += 1
        all_pips_counter.update(outcome)
        sum_counter[sum(outcome)] += 1

    best_combo, best_combo_hits = combo_counter.most_common(1)[0]
    combo_pct = round((best_combo_hits / num_simulations) * 100.0, 1)

    total_pip_samples = num_simulations * num_dice
    pip_dist = {
        face: round((all_pips_counter.get(face, 0) / total_pip_samples) * 100.0, 1)
        for face in range(1, 7)
    }
    common_pip_face = max(all_pips_counter.items(), key=lambda x: (x[1], x[0]))[0]

    best_sum, best_sum_hits = sum_counter.most_common(1)[0]
    sum_pct = round((best_sum_hits / num_simulations) * 100.0, 1)

    return {
        "dice_count": num_dice,
        "predicted_faces": list(best_combo),
        "combo_confidence_pct": combo_pct,
        "common_pip_face": common_pip_face,
        "pip_distribution": pip_dist,
        "predicted_sum": best_sum,
        "sum_confidence_pct": sum_pct,
        "simulations": num_simulations,
    }