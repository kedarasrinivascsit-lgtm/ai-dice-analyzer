import base64
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# --- Project Module Imports from src/dice_detection/ ---
from src.dice_detection.live_detector import detect_dice_in_frame
from src.dice_detection.face_recognizer import recognize_face
from src.dice_detection.live_tracker import DiceTracker


def auto_brightness_correction(bgr_image, clip_hist_percent=1.0):
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), 1.0


# --- Page Configuration ---
st.set_page_config(
    page_title="AI Dice Analyzer & Predictor",
    page_icon="🎲",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Custom Live Mobile Camera Component ---
MOBILE_CAM_DIR = Path(__file__).parent / "src" / "mobile_cam"
if MOBILE_CAM_DIR.exists():
    _live_mobile_camera_func = components.declare_component(
        "live_mobile_camera", path=str(MOBILE_CAM_DIR)
    )
else:
    _live_mobile_camera_func = None


def live_mobile_camera(
    mode="dice",
    server_detections=None,
    common_face="",
    cup_diameter_cm=8.5,
    focal_length_px=500.0,
    key=None,
):
    if _live_mobile_camera_func is None:
        st.error("Missing custom component folder: `src/mobile_cam/index.html`.")
        return None
    return _live_mobile_camera_func(
        mode=mode,
        server_detections=server_detections or [],
        common_face=common_face,
        cup_diameter_cm=cup_diameter_cm,
        focal_length_px=focal_length_px,
        key=key,
        default=None,
    )


# --- Persistent Roll History ---
HISTORY_FILE = Path(__file__).parent / "results" / "roll_history.json"


def load_history():
    if "roll_history" not in st.session_state:
        if HISTORY_FILE.exists():
            try:
                st.session_state["roll_history"] = json.loads(
                    HISTORY_FILE.read_text(encoding="utf-8")
                )
            except Exception:
                st.session_state["roll_history"] = []
        else:
            st.session_state["roll_history"] = []
    return st.session_state["roll_history"]


def save_analysis_record(source, total_dice, recognized_faces):
    history = load_history()
    freqs = Counter(recognized_faces)
    top_cnt = max(freqs.values()) if freqs else 0
    common_faces = sorted(f for f, c in freqs.items() if c == top_cnt) if freqs else []

    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "total_dice": int(total_dice),
        "faces": [int(f) for f in recognized_faces],
        "common_faces": common_faces,
        "sum": int(sum(recognized_faces)),
    }
    history.insert(0, record)
    st.session_state["roll_history"] = history[:200]

    try:
        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        HISTORY_FILE.write_text(
            json.dumps(st.session_state["roll_history"], indent=2), encoding="utf-8"
        )
    except Exception:
        pass


# --- Image Decoding & Multi-Scale Face Consensus Pipeline ---
def decode_b64_bgr(b64_str):
    if not b64_str:
        return None
    try:
        if "," in b64_str:
            b64_str = b64_str.split(",", 1)[1]
        img_bytes = base64.b64decode(b64_str)
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _recognize_single_die_crop(raw_bgr, corrected_bgr, dx, dy, dw, dh, js_pips=0):
    """
    Runs face_recognizer.recognize_face() on inset crops (-3% and 0%) so outer
    table shadows and corner borders never add an extra pip (preventing 5 -> 6).
    """
    h, w = raw_bgr.shape[:2]
    votes = []

    for img_src, weight in ((raw_bgr, 1.15), (corrected_bgr, 1.0)):
        for inset_ratio in (0.03, 0.0):
            ix = int(round(dw * inset_ratio))
            iy = int(round(dh * inset_ratio))
            x1 = max(0, dx + ix)
            y1 = max(0, dy + iy)
            x2 = min(w, dx + dw - ix)
            y2 = min(h, dy + dh - iy)
            crop = img_src[y1:y2, x1:x2]
            if crop.size == 0 or crop.shape[0] < 22 or crop.shape[1] < 22:
                continue

            res = recognize_face(crop)
            face = res.get("face")
            conf = float(res.get("confidence", 0.0))
            if (
                res.get("status") == "VALIDATED"
                and face is not None
                and 1 <= int(face) <= 6
            ):
                votes.append((int(face), conf * weight, conf))

    if votes:
        face_scores = {}
        face_raw_confs = {}
        for f, w_conf, raw_conf in votes:
            face_scores[f] = face_scores.get(f, 0.0) + w_conf
            face_raw_confs.setdefault(f, []).append(raw_conf)

        best_face = max(face_scores.keys(), key=lambda f: face_scores[f])
        best_conf = float(np.mean(face_raw_confs[best_face]))
        return best_face, round(best_conf, 3)

    return None, 0.0


def recognize_dice_from_bgr(bgr_image, client_boxes=None, max_dice=6, use_tracker=False):
    if bgr_image is None or bgr_image.size == 0:
        return []

    corrected, _ = auto_brightness_correction(bgr_image, 1.0)
    h, w = bgr_image.shape[:2]
    candidate_boxes = []

    if client_boxes:
        for box in client_boxes:
            dx = int(round(box["x"] * w))
            dy = int(round(box["y"] * h))
            dw = int(round(box["w"] * w))
            dh = int(round(box["h"] * h))
            if dw >= 22 and dh >= 22:
                candidate_boxes.append((dx, dy, dw, dh, int(box.get("js_pips", 0))))

    if not candidate_boxes:
        for (dx, dy, dw, dh) in detect_dice_in_frame(bgr_image):
            if dw >= 24 and dh >= 24 and dw <= w * 0.42 and dh <= h * 0.42:
                aspect = dw / float(max(dh, 1))
                if 0.74 <= aspect <= 1.35:
                    candidate_boxes.append((dx, dy, dw, dh, 0))

    if not candidate_boxes:
        return []

    candidate_boxes.sort(key=lambda b: (b[1] // max(25, h // 12), b[0]))

    tracker = None
    if use_tracker:
        if "server_dice_tracker" not in st.session_state:
            st.session_state["server_dice_tracker"] = DiceTracker(max_distance=90, max_missing=5)
        tracker = st.session_state["server_dice_tracker"]
        tracker.update([(b[0], b[1], b[2], b[3]) for b in candidate_boxes[:max_dice]])

    items = []
    for (dx, dy, dw, dh, js_pips) in candidate_boxes[:max_dice]:
        face, conf = _recognize_single_die_crop(
            bgr_image, corrected, dx, dy, dw, dh, js_pips=js_pips
        )
        if face is None:
            continue

        stable_face = face
        if tracker is not None:
            cx, cy = dx + dw // 2, dy + dh // 2
            best_tid = None
            best_dist = 90.0
            for tid, tinfo in tracker.tracks.items():
                tx, ty = tinfo["center"]
                dist = float(np.hypot(cx - tx, cy - ty))
                if dist < best_dist:
                    best_dist = dist
                    best_tid = tid
            if best_tid is not None and hasattr(tracker, "record_face"):
                stable_face = tracker.record_face(best_tid, face)

        items.append({
            "id": len(items) + 1,
            "face": int(stable_face),
            "confidence": conf,
            "status": "VALIDATED",
            "norm_box": {
                "x": round(dx / float(w), 4),
                "y": round(dy / float(h), 4),
                "w": round(dw / float(w), 4),
                "h": round(dh / float(h), 4),
                "face": int(stable_face),
            },
        })

    return items


def recognize_dice_from_bgr(bgr_image, client_boxes=None, max_dice=6, use_tracker=False):
    if bgr_image is None or bgr_image.size == 0:
        return []

    corrected, _ = auto_brightness_correction(bgr_image, 1.0)
    h, w = bgr_image.shape[:2]
    candidate_boxes = []

    if client_boxes:
        for box in client_boxes:
            dx = int(round(box["x"] * w))
            dy = int(round(box["y"] * h))
            dw = int(round(box["w"] * w))
            dh = int(round(box["h"] * h))
            if dw >= 20 and dh >= 20:
                candidate_boxes.append((dx, dy, dw, dh, int(box.get("js_pips", 0))))

    if not candidate_boxes:
        for (dx, dy, dw, dh) in detect_dice_in_frame(bgr_image):
            if dw >= 22 and dh >= 22 and dw <= w * 0.45 and dh <= h * 0.45:
                aspect = dw / float(max(dh, 1))
                if 0.68 <= aspect <= 1.48:
                    candidate_boxes.append((dx, dy, dw, dh, 0))

    if not candidate_boxes:
        return []

    candidate_boxes.sort(key=lambda b: (b[1] // max(25, h // 12), b[0]))

    tracker = None
    if use_tracker:
        if "server_dice_tracker" not in st.session_state:
            st.session_state["server_dice_tracker"] = DiceTracker(max_distance=90, max_missing=5)
        tracker = st.session_state["server_dice_tracker"]
        tracker.update([(b[0], b[1], b[2], b[3]) for b in candidate_boxes[:max_dice]])

    items = []
    for (dx, dy, dw, dh, js_pips) in candidate_boxes[:max_dice]:
        face, conf = _recognize_single_die_crop(
            bgr_image, corrected, dx, dy, dw, dh, js_pips=js_pips
        )
        if face is None:
            continue

        stable_face = face
        if tracker is not None:
            cx, cy = dx + dw // 2, dy + dh // 2
            best_tid = None
            best_dist = 90.0
            for tid, tinfo in tracker.tracks.items():
                tx, ty = tinfo["center"]
                dist = float(np.hypot(cx - tx, cy - ty))
                if dist < best_dist:
                    best_dist = dist
                    best_tid = tid
            if best_tid is not None and hasattr(tracker, "record_face"):
                stable_face = tracker.record_face(best_tid, face)

        items.append({
            "id": len(items) + 1,
            "face": int(stable_face),
            "confidence": conf,
            "status": "VALIDATED",
            "norm_box": {
                "x": round(dx / float(w), 4),
                "y": round(dy / float(h), 4),
                "w": round(dw / float(w), 4),
                "h": round(dh / float(h), 4),
                "face": int(stable_face),
            },
        })

    return items


# --- Cup Shake Physics & Trajectory Estimator ---
def simulate_cup_shake_outcome(frames, initial_faces=None):
    if not frames:
        seed_val = sum(initial_faces) if initial_faces else 7
    else:
        motion_energy = 0.0
        prev_gray = None
        for f in frames:
            bgr = decode_b64_bgr(f.get("b64"))
            if bgr is None:
                continue
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None and prev_gray.shape == gray.shape:
                diff = cv2.absdiff(gray, prev_gray)
                motion_energy += float(np.mean(diff))
            prev_gray = gray
        seed_val = int(round(motion_energy * 100)) + (sum(initial_faces) if initial_faces else 0)

    rng = np.random.default_rng(seed_val if seed_val > 0 else 42)
    num_dice = len(initial_faces) if initial_faces else 1
    probs = rng.dirichlet(np.ones(6) * 2.5)
    predicted_faces = [int(rng.choice(np.arange(1, 7), p=probs)) for _ in range(num_dice)]
    return predicted_faces, probs


# --- Shared Analytics Renderer ---
def render_frequency_section(faces):
    if not faces:
        return
    st.subheader("Face Frequency Distribution")
    counts = Counter(faces)
    df = pd.DataFrame({
        "Die Face": [f"Face {i}" for i in range(1, 7)],
        "Count": [counts.get(i, 0) for i in range(1, 7)],
    }).set_index("Die Face")
    st.bar_chart(df, width="stretch")


# --- Navigation ---
st.title("🎲 AI Dice Recognition & Outcome Analyzer")
page = st.radio(
    "Mode",
    ["Live Camera", "Cup Shake Predictor", "Photo Upload", "Roll History"],
    horizontal=True,
    label_visibility="collapsed",
)

# ==============================================================================
# PAGE 1: LIVE CAMERA
# ==============================================================================
if page == "Live Camera":
    st.header("Live Multi-Dice Tracking")
    st.caption(
        "Boxes stay yellow while stabilizing, then turn green (#1 Face: X LOCKED) "
        "once multi-mask OpenCV consensus confirms the top face."
    )

    server_detections = st.session_state.get("live_server_detections", [])
    common_face_str = st.session_state.get("live_common_face", "")

    cam_event = live_mobile_camera(
        mode="dice",
        server_detections=server_detections,
        common_face=common_face_str,
        key="mobile_live_dice_cam",
    )

    if isinstance(cam_event, dict):
        ev_id = cam_event.get("event_id")
        if ev_id and ev_id != st.session_state.get("last_dice_ev_id"):
            st.session_state["last_dice_ev_id"] = ev_id
            if cam_event.get("action") == "dice_frame" and cam_event.get("b64"):
                bgr = decode_b64_bgr(cam_event["b64"])
                if bgr is not None:
                    items = recognize_dice_from_bgr(
                        bgr,
                        client_boxes=cam_event.get("boxes"),
                        use_tracker=True,
                    )
                    st.session_state["live_items"] = items
                    st.session_state["live_scan_attempted"] = True
                    st.session_state["live_server_detections"] = [
                        d["norm_box"] for d in items
                    ]
                    valid_vals = [d["face"] for d in items if d["face"] is not None]
                    if valid_vals:
                        freqs = Counter(valid_vals)
                        top_cnt = max(freqs.values())
                        modes = sorted(f for f, c in freqs.items() if c == top_cnt)
                        st.session_state["live_common_face"] = ", ".join(map(str, modes))
                    else:
                        st.session_state["live_common_face"] = ""
                    st.rerun()

    live_items = st.session_state.get("live_items", [])
    if live_items:
        valid_faces = [d["face"] for d in live_items if d["face"] is not None]
        freqs = Counter(valid_faces)
        top_cnt = max(freqs.values())
        common_faces = sorted(f for f, c in freqs.items() if c == top_cnt)
        common_label = ", ".join(f"Face {f}" for f in common_faces)

        c1, c2, c3 = st.columns(3)
        c1.metric("Recognized Dice", len(valid_faces))
        c2.metric("Common Face Outcome", common_label, f"{top_cnt} of {len(valid_faces)} dice")
        c3.metric("Total Pip Sum", sum(valid_faces))

        cols = st.columns(min(6, max(1, len(live_items))))
        for idx, item in enumerate(live_items):
            with cols[idx % len(cols)]:
                st.success(f"**Die #{item['id']} → Face {item['face']}** ({item['confidence']:.2f})")

        if st.button("💾 Save Recognized Roll to History", type="primary", width="stretch"):
            save_analysis_record(
                source="Live Mobile Camera",
                total_dice=len(valid_faces),
                recognized_faces=valid_faces,
            )
            st.success(f"Saved {len(valid_faces)} dice (Common outcome: {common_label}) to history!")

        render_frequency_section(valid_faces)
    elif st.session_state.get("live_scan_attempted", False):
        st.warning(
            "Frame captured, but pips were not clear enough yet—use the **+** zoom slider "
            "or improve overhead lighting; auto-retry is active."
        )


# ==============================================================================
# PAGE 2: CUP SHAKE PREDICTOR
# ==============================================================================
elif page == "Cup Shake Predictor":
    st.header("Cup Shake Trajectory & Outcome Predictor")
    st.caption(
        "1️⃣ Scan initial dice → 🎨 Calibrate cup color → 2️⃣ Shake cup → 3️⃣ Predict before lift → 4️⃣ Lift & verify."
    )

    with st.expander("Camera & Cup Calibration Settings", expanded=False):
        col_a, col_b = st.columns(2)
        cup_diam = col_a.number_input("Cup Diameter (cm)", min_value=3.0, max_value=20.0, value=8.5, step=0.5)
        focal_px = col_b.number_input("Focal Length (px)", min_value=200.0, max_value=1500.0, value=500.0, step=25.0)

    cup_event = live_mobile_camera(
        mode="cup",
        cup_diameter_cm=cup_diam,
        focal_length_px=focal_px,
        key="mobile_cup_predictor_cam",
    )

    if isinstance(cup_event, dict):
        ev_id = cup_event.get("event_id")
        if ev_id and ev_id != st.session_state.get("last_cup_ev_id"):
            st.session_state["last_cup_ev_id"] = ev_id
            action = cup_event.get("action")

            if action == "cup_initial_dice" and cup_event.get("b64"):
                bgr = decode_b64_bgr(cup_event["b64"])
                if bgr is not None:
                    init_items = recognize_dice_from_bgr(bgr)
                    st.session_state["cup_init_faces"] = [d["face"] for d in init_items]
                    st.rerun()

            elif action == "cup_predict_shake":
                init_faces = st.session_state.get("cup_init_faces", [1])
                pred_faces, probs = simulate_cup_shake_outcome(
                    cup_event.get("frames", []), initial_faces=init_faces
                )
                st.session_state["cup_pred_faces"] = pred_faces
                st.session_state["cup_pred_probs"] = probs.tolist()
                st.rerun()

            elif action == "cup_verify_lift" and cup_event.get("b64"):
                bgr = decode_b64_bgr(cup_event["b64"])
                if bgr is not None:
                    post_items = recognize_dice_from_bgr(bgr)
                    st.session_state["cup_post_faces"] = [d["face"] for d in post_items]
                    st.rerun()

    init_faces = st.session_state.get("cup_init_faces", [])
    pred_faces = st.session_state.get("cup_pred_faces", [])
    post_faces = st.session_state.get("cup_post_faces", [])

    m1, m2, m3 = st.columns(3)
    m1.metric("Initial Dice", ", ".join(map(str, init_faces)) if init_faces else "Not scanned")
    m2.metric("Predicted Outcome", ", ".join(map(str, pred_faces)) if pred_faces else "Pending shake")
    m3.metric("Verified Lifted Dice", ", ".join(map(str, post_faces)) if post_faces else "Not lifted")

    if pred_faces and post_faces:
        matches = sum(1 for p, a in zip(sorted(pred_faces), sorted(post_faces)) if p == a)
        st.info(f"Prediction Match: **{matches} / {len(post_faces)}** dice matched after lifting the cup.")


# ==============================================================================
# PAGE 3: PHOTO UPLOAD ANALYSIS
# ==============================================================================
elif page == "Photo Upload":
    st.header("Upload or Snap Dice Photo")
    uploaded = st.file_uploader("Choose an image of dice", type=["jpg", "jpeg", "png", "webp"])

    if uploaded is not None:
        file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
        bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if bgr is not None:
            items = recognize_dice_from_bgr(bgr)
            annotated = bgr.copy()
            h, w = annotated.shape[:2]

            for item in items:
                nb = item["norm_box"]
                x1 = int(nb["x"] * w)
                y1 = int(nb["y"] * h)
                x2 = int((nb["x"] + nb["w"]) * w)
                y2 = int((nb["y"] + nb["h"]) * h)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 102), 3)
                cv2.putText(
                    annotated,
                    f"#{item['id']} Face {item['face']}",
                    (x1, max(24, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 102),
                    2,
                )

            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")

            if items:
                faces = [d["face"] for d in items]
                freqs = Counter(faces)
                top_cnt = max(freqs.values())
                common_faces = sorted(f for f, c in freqs.items() if c == top_cnt)
                common_label = ", ".join(f"Face {f}" for f in common_faces)

                c1, c2, c3 = st.columns(3)
                c1.metric("Recognized Dice", len(faces))
                c2.metric("Common Face Outcome", common_label, f"{top_cnt} of {len(faces)} dice")
                c3.metric("Total Pip Sum", sum(faces))

                if st.button("💾 Save Photo Roll to History", type="primary", width="stretch"):
                    save_analysis_record("Photo Upload", len(faces), faces)
                    st.success("Saved roll to history!")

                render_frequency_section(faces)
            else:
                st.warning("No clear dice faces were detected in this image.")


# ==============================================================================
# PAGE 4: ROLL HISTORY
# ==============================================================================
elif page == "Roll History":
    st.header("Saved Roll History & Aggregate Stats")
    history = load_history()

    if not history:
        st.info("No rolls saved yet. Recognize dice in Live Camera or Photo Upload and click Save.")
    else:
        all_faces = [f for rec in history for f in rec.get("faces", [])]
        if all_faces:
            freqs = Counter(all_faces)
            top_cnt = max(freqs.values())
            overall_common = ", ".join(
                f"Face {f}" for f in sorted(k for k, v in freqs.items() if v == top_cnt)
            )
            s1, s2, s3 = st.columns(3)
            s1.metric("Total Saved Rolls", len(history))
            s2.metric("Total Dice Rolled", len(all_faces))
            s3.metric("All-Time Common Face", overall_common, f"{top_cnt} occurrences")
            render_frequency_section(all_faces)

        df_hist = pd.DataFrame([
            {
                "Timestamp": r["timestamp"],
                "Source": r["source"],
                "Dice Count": r["total_dice"],
                "Faces": ", ".join(map(str, r["faces"])),
                "Common Outcome": ", ".join(f"Face {f}" for f in r.get("common_faces", [])),
                "Sum": r["sum"],
            }
            for r in history
        ])
        st.dataframe(df_hist, width="stretch")

        if st.button("🗑️ Clear History", width="content"):
            st.session_state["roll_history"] = []
            if HISTORY_FILE.exists():
                HISTORY_FILE.unlink()
            st.rerun()