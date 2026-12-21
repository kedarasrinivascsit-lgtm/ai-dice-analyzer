import streamlit as st
import streamlit.components.v1 as components
import cv2
import numpy as np
import pandas as pd
import sys
import base64
import tempfile
import csv
from datetime import datetime
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.dice_detection.dice_detector import detect_dice
from src.dice_detection.live_detector import detect_dice_in_frame
from src.dice_detection.face_recognizer import recognize_face
from src.physics.cup_shake_predictor import (
    CupMotionTracker,
    predict_roll_from_trajectory,
)

# Register native HTML5/JS live camera component (works on mobile without WebRTC drops)
MOBILE_CAM_DIR = ROOT / "src" / "mobile_cam"
live_mobile_camera = components.declare_component(
    "live_mobile_camera",
    path=str(MOBILE_CAM_DIR),
)

HISTORY_CSV = ROOT / "results" / "analysis_history.csv"
HISTORY_COLUMNS = [
    "timestamp",
    "source",
    "total_dice",
    "validated_dice",
    "uncertain_dice",
    "recognized_values",
    "most_frequent",
    "freq_1",
    "freq_2",
    "freq_3",
    "freq_4",
    "freq_5",
    "freq_6",
]


# ---------------- HISTORY & ANALYTICS HELPERS ----------------

def save_analysis_record(source, total_dice, recognized_faces):
    """Appends a validated analysis session to results/analysis_history.csv."""
    HISTORY_CSV.parent.mkdir(parents=True, exist_ok=True)
    file_exists = HISTORY_CSV.exists() and HISTORY_CSV.stat().st_size > 0

    validated_count = len(recognized_faces)
    uncertain_count = max(0, total_dice - validated_count)
    frequencies = Counter(recognized_faces)

    if frequencies:
        highest = max(frequencies.values())
        most_freq_list = sorted(
            face for face, cnt in frequencies.items() if cnt == highest
        )
        most_frequent_str = ", ".join(map(str, most_freq_list))
    else:
        most_frequent_str = "None"

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "total_dice": int(total_dice),
        "validated_dice": int(validated_count),
        "uncertain_dice": int(uncertain_count),
        "recognized_values": ", ".join(map(str, recognized_faces)) if recognized_faces else "None",
        "most_frequent": most_frequent_str,
        "freq_1": frequencies.get(1, 0),
        "freq_2": frequencies.get(2, 0),
        "freq_3": frequencies.get(3, 0),
        "freq_4": frequencies.get(4, 0),
        "freq_5": frequencies.get(5, 0),
        "freq_6": frequencies.get(6, 0),
    }

    with open(HISTORY_CSV, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def load_analysis_history():
    """Loads saved analysis records as a DataFrame."""
    if not HISTORY_CSV.exists() or HISTORY_CSV.stat().st_size == 0:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    try:
        df = pd.read_csv(HISTORY_CSV)
        return df.iloc[::-1].reset_index(drop=True)
    except Exception:
        return pd.DataFrame(columns=HISTORY_COLUMNS)


def render_frequency_section(recognized_faces, key_prefix="freq"):
    """Renders frequency counts, percentages, bar chart, and mode."""
    st.subheader("Face Frequency Analysis")

    frequencies = Counter(recognized_faces)
    total_valid = len(recognized_faces)

    chart_data = {
        f"Face {face}": frequencies.get(face, 0)
        for face in range(1, 7)
    }
    st.bar_chart(chart_data)

    table_rows = []
    for face in range(1, 7):
        count = frequencies.get(face, 0)
        pct = (count / total_valid * 100.0) if total_valid > 0 else 0.0
        table_rows.append({
            "Die Face": f"Face {face}",
            "Count": count,
            "Percentage": f"{pct:.1f}%"
        })

    st.dataframe(
        pd.DataFrame(table_rows),
        use_container_width=True,
        hide_index=True,
        key=f"{key_prefix}_table"
    )

    if recognized_faces:
        highest = max(frequencies.values())
        most_frequent = [
            face
            for face, count in frequencies.items()
            if count == highest
        ]
        st.success(
            "Most frequent face: "
            + ", ".join(map(str, sorted(most_frequent)))
            + f" ({highest} occurrence{'s' if highest != 1 else ''})"
        )
    else:
        st.warning("No faces were confidently recognized.")


# ---------------- IMAGE DECODING & VISION PIPELINE ----------------

def decode_b64_bgr(b64_str):
    raw = base64.b64decode(b64_str)
    arr = np.frombuffer(raw, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def auto_brightness_correction(frame, previous_gamma=1.0):
    if frame is None or frame.size == 0:
        return frame, previous_gamma

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(np.percentile(gray, 90))
    target_brightness = 205.0

    if brightness <= 1:
        desired_gamma = 1.0
    elif brightness >= 254:
        desired_gamma = 2.0
    else:
        desired_gamma = (
            np.log(target_brightness / 255.0) /
            np.log(brightness / 255.0)
        )

    desired_gamma = float(np.clip(desired_gamma, 0.65, 2.0))
    gamma = previous_gamma * 0.85 + desired_gamma * 0.15
    gamma = float(np.clip(gamma, 0.65, 2.0))

    inverse_gamma = 1.0 / gamma
    lookup_table = np.array([
        ((value / 255.0) ** inverse_gamma) * 255
        for value in range(256)
    ]).clip(0, 255).astype(np.uint8)

    return cv2.LUT(frame, lookup_table), gamma


def _vote_face_on_padded_crops(corrected_bgr, dx, dy, dw, dh):
    """Evaluates recognize_face across 0%, +8%, and +14% crop margins to prevent clipped pips."""
    h, w = corrected_bgr.shape[:2]
    votes = []
    best_conf = 0.0

    for pad_ratio in (0.0, 0.08, 0.14):
        px = int(round(dw * pad_ratio))
        py = int(round(dh * pad_ratio))
        x1 = max(0, dx - px)
        y1 = max(0, dy - py)
        x2 = min(w, dx + dw + px)
        y2 = min(h, dy + dh + py)
        crop = corrected_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        resized = cv2.resize(crop, (240, 240), interpolation=cv2.INTER_AREA)
        res = recognize_face(resized)
        face = res.get("face")
        conf = float(res.get("confidence", 0.0))
        if face is not None and 1 <= int(face) <= 6:
            votes.append((int(face), conf, res.get("status") == "VALIDATED"))
            if conf > best_conf:
                best_conf = conf

    if not votes:
        return None, 0.0

    # Prefer validated votes first; break ties by highest confidence
    validated_votes = [v for v in votes if v[2]]
    pool = validated_votes if validated_votes else votes
    counts = Counter(v[0] for v in pool)
    winner_face = max(
        counts.keys(),
        key=lambda f: (counts[f], max(v[1] for v in pool if v[0] == f)),
    )
    winner_conf = max(v[1] for v in pool if v[0] == winner_face)
    return winner_face, winner_conf


def recognize_dice_from_bgr(bgr_image, max_dice=6):
    corrected, _ = auto_brightness_correction(bgr_image, 1.0)
    h, w = corrected.shape[:2]
    raw_boxes = sorted(detect_dice_in_frame(corrected), key=lambda b: (b[1] // 60, b[0]))

    items = []
    for (dx, dy, dw, dh) in raw_boxes:
        if dw < 22 or dh < 22 or dw > w * 0.48 or dh > h * 0.48:
            continue
        aspect = dw / float(max(dh, 1))
        if aspect < 0.62 or aspect > 1.60:
            continue

        face, conf = _vote_face_on_padded_crops(corrected, dx, dy, dw, dh)
        if face is None:
            continue

        items.append({
            "id": len(items) + 1,
            "face": face,
            "confidence": conf,
            "status": "VALIDATED",
            "norm_box": {
                "x": round(dx / float(w), 4),
                "y": round(dy / float(h), 4),
                "w": round(dw / float(w), 4),
                "h": round(dh / float(h), 4),
                "face": face,
            },
        })
        if len(items) >= max_dice:
            break

    # Fallback to full board detector if live frame detector missed under angled lighting
    if not items:
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
                cv2.imwrite(tf.name, corrected)
                temp_path = tf.name
            crops = detect_dice(temp_path)
            for idx, die_crop in enumerate(crops[:max_dice], start=1):
                resized = cv2.resize(die_crop, (240, 240), interpolation=cv2.INTER_AREA)
                res = recognize_face(resized)
                face = res.get("face")
                if face is not None and 1 <= int(face) <= 6:
                    items.append({
                        "id": idx,
                        "face": int(face),
                        "confidence": float(res.get("confidence", 0.0)),
                        "status": "VALIDATED",
                        "norm_box": {
                            "x": round(0.15 * idx, 4),
                            "y": 0.45,
                            "w": 0.12,
                            "h": 0.12,
                            "face": int(face),
                        },
                    })
        except Exception:
            pass
        finally:
            if temp_path and Path(temp_path).exists():
                Path(temp_path).unlink()

    return items


def run_physics_on_buffered_frames(frames_payload, initial_faces, cup_diameter_cm, focal_length_px, num_sims):
    tracker = CupMotionTracker(
        cup_diameter_m=cup_diameter_cm / 100.0,
        focal_length_px=float(focal_length_px),
    )
    gamma = 1.0
    calibrated = False

    for item in frames_payload:
        bgr = decode_b64_bgr(item["b64"])
        if bgr is None:
            continue
        bgr, gamma = auto_brightness_correction(bgr, gamma)
        h, w = bgr.shape[:2]
        if not calibrated:
            roi_w, roi_h = int(w * 0.26), int(h * 0.36)
            rx1, ry1 = (w - roi_w) // 2, (h - roi_h) // 2
            tracker.calibrate_cup_color(bgr, (rx1, ry1, roi_w, roi_h))
            calibrated = True
        tracker.track_frame(bgr, float(item.get("t", 0.0)))

    pred = predict_roll_from_trajectory(
        trajectory=tracker.trajectory,
        initial_top_faces=initial_faces,
        num_simulations=num_sims,
    )
    return pred, len(tracker.trajectory)


# ---------------- PAGE CONFIGURATION & MOBILE UI ----------------

st.set_page_config(
    page_title="AI Dice Analyzer",
    page_icon="🎲",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown(
    """
    <style>
    @media (max-width: 768px) {
        .block-container {
            padding-top: 0.75rem !important;
            padding-left: 0.55rem !important;
            padding-right: 0.55rem !important;
        }
        h1 { font-size: 1.4rem !important; }
        h2 { font-size: 1.15rem !important; }
        .stButton > button {
            min-height: 44px !important;
            font-size: 0.95rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🎲 AI DICE ANALYZER")

NAV_PAGES = [
    "Live Camera",
    "Cup Physics Predictor",
    "Analyze Dice",
    "Dashboard",
    "Analysis History",
    "About Project",
]

page = st.radio(
    "Navigate",
    NAV_PAGES,
    horizontal=True,
    label_visibility="collapsed",
)

st.divider()


# ---------------- LIVE CAMERA (REAL-TIME MOBILE & DESKTOP) ----------------

if page == "Live Camera":
    st.header("Live Multi-Dice Tracking")
    st.caption(
        "Boxes stay yellow (#1 Reading...) until OpenCV confirms the pip count, "
        "then turn green (#1 Face: X LOCKED) and display the common face outcome below."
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
                    items = recognize_dice_from_bgr(bgr)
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

        if st.button("💾 Save Recognized Roll to History", type="primary", use_container_width=True):
            save_analysis_record(
                source="Live Mobile Camera",
                total_dice=len(valid_faces),
                recognized_faces=valid_faces,
            )
            st.success(f"Saved {len(valid_faces)} dice (Common outcome: {common_label}) to history!")

        render_frequency_section(valid_faces, key_prefix="live_mobile")
    elif st.session_state.get("live_scan_attempted", False):
        st.warning(
            "Frame captured, but pips were not clear enough yet—use the **+** zoom slider "
            "or improve overhead lighting; auto-retry is active."
        )

# ---------------- CUP PHYSICS PREDICTOR (REAL-TIME MOBILE & DESKTOP) ----------------

elif page == "Cup Physics Predictor":
    st.header("🔮 Live Opaque Cup Physics Predictor (1–6 Dice)")

    with st.expander("⚙️ Cup & Camera Calibration (1–2 Feet)", expanded=False):
        cal1, cal2, cal3 = st.columns(3)
        cup_diameter_cm = cal1.number_input(
            "Cup Outer Diameter (cm)", min_value=5.0, max_value=16.0, value=8.5, step=0.5
        )
        focal_length_px = cal2.number_input(
            "Camera Focal Length (px)", min_value=250.0, max_value=1200.0, value=500.0, step=25.0
        )
        num_sims = cal3.slider(
            "Monte Carlo Rollouts", min_value=10, max_value=100, value=40, step=10
        )

    cup_event = live_mobile_camera(
        mode="cup",
        cup_diameter_cm=float(cup_diameter_cm),
        focal_length_px=float(focal_length_px),
        key="mobile_live_cup_cam",
    )

    def _parse_active_faces(raw_text, count):
        vals = []
        for tok in raw_text.replace(",", " ").split():
            if tok.isdigit() and 1 <= int(tok) <= 6:
                vals.append(int(tok))
        while len(vals) < count:
            vals.append(1)
        return vals[:count]

    default_init = st.session_state.get("cup_init_faces", [1, 1])
    setup_col1, setup_col2 = st.columns([1, 2])
    with setup_col1:
        dice_count_input = st.number_input(
            "Dice Count (1–6)",
            min_value=1,
            max_value=6,
            value=min(6, max(1, len(default_init))),
            step=1,
        )
    with setup_col2:
        default_faces_str = ", ".join(
            map(str, (default_init + [1] * 6)[: int(dice_count_input)])
        )
        manual_faces_str = st.text_input(
            "Starting Top Faces (auto-filled by Step 1 or edit)",
            value=default_faces_str,
        )

    active_initial_faces = _parse_active_faces(manual_faces_str, int(dice_count_input))

    if isinstance(cup_event, dict):
        ev_id = cup_event.get("event_id")
        if ev_id and ev_id != st.session_state.get("last_cup_ev_id"):
            st.session_state["last_cup_ev_id"] = ev_id
            action = cup_event.get("action")

            if action == "cup_initial_dice" and cup_event.get("b64"):
                bgr = decode_b64_bgr(cup_event["b64"])
                if bgr is not None:
                    items = recognize_dice_from_bgr(bgr, max_dice=6)
                    scanned = [d["face"] for d in items if d["face"] is not None]
                    if scanned:
                        st.session_state["cup_init_faces"] = scanned
                        st.rerun()

            elif action == "cup_predict_shake":
                frames_payload = cup_event.get("frames", [])
                pred, pts_count = run_physics_on_buffered_frames(
                    frames_payload=frames_payload,
                    initial_faces=active_initial_faces,
                    cup_diameter_cm=cup_diameter_cm,
                    focal_length_px=focal_length_px,
                    num_sims=num_sims,
                )
                st.session_state["physics_prediction"] = pred
                st.session_state["physics_initial"] = active_initial_faces
                st.session_state["tracked_pts"] = pts_count

            elif action == "cup_verify_lift" and cup_event.get("b64"):
                bgr = decode_b64_bgr(cup_event["b64"])
                if bgr is not None:
                    items = recognize_dice_from_bgr(bgr, max_dice=6)
                    st.session_state["cup_verified_faces"] = sorted(
                        [d["face"] for d in items if d["face"] is not None]
                    )

    pred_result = st.session_state.get("physics_prediction")
    if pred_result is not None:
        st.divider()
        st.subheader(
            f"Physics Prediction ({pred_result['dice_count']} Dice | {st.session_state.get('tracked_pts', 0)} Tracked Frames)"
        )

        p1, p2, p3, p4 = st.columns(4)
        p1.metric(
            "Starting Dice",
            ", ".join(map(str, st.session_state.get("physics_initial", [1]))),
        )
        p2.metric(
            "Most Common Pip Count",
            f"Face {pred_result['common_pip_face']}",
            f"{pred_result['pip_distribution'].get(pred_result['common_pip_face'], 0.0)}% share",
        )
        p3.metric(
            "Most Likely Combination",
            ", ".join(map(str, pred_result["predicted_faces"])),
            f"{pred_result['combo_confidence_pct']}% of rollouts",
        )
        p4.metric(
            "Predicted Total Sum",
            f"{pred_result['predicted_sum']}",
            f"{pred_result['sum_confidence_pct']}% probability",
        )

        dist_chart = {
            f"Face {f}": pred_result["pip_distribution"].get(f, 0.0)
            for f in range(1, 7)
        }
        st.bar_chart(dist_chart)

    actual_list = st.session_state.get("cup_verified_faces", [])
    if actual_list:
        actual_common = Counter(actual_list).most_common(1)[0][0]
        st.info(
            f"**Actual Lifted Dice ({len(actual_list)}):** {actual_list} | "
            f"**Actual Most Common Pip:** Face {actual_common} | "
            f"**Actual Total Sum:** {sum(actual_list)}"
        )
        if st.button("💾 Save Verified Multi-Die Roll to History", use_container_width=True):
            save_analysis_record(
                source=f"Cup Physics Predictor ({len(actual_list)} Dice)",
                total_dice=len(actual_list),
                recognized_faces=actual_list,
            )
            st.success("Saved verified roll to history!")


# ---------------- IMAGE ANALYSIS ----------------

elif page == "Analyze Dice":
    st.header("Dice Board Analysis")

    uploaded_file = st.file_uploader("Upload Dice Board Image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        image_array = np.frombuffer(image_bytes, np.uint8)
        original_image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if original_image is None:
            st.error("Unable to read this image.")
        else:
            st.image(
                cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB),
                caption="Uploaded Dice Board",
                use_container_width=True
            )

            if st.button("🔍 Analyze Dice", type="primary", use_container_width=True):
                temp_path = None
                with st.spinner("Detecting and recognizing dice..."):
                    try:
                        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as temp_file:
                            temp_file.write(image_bytes)
                            temp_path = temp_file.name

                        detected_dice = detect_dice(temp_path)
                        face_results = []

                        for index, die_image in enumerate(detected_dice, start=1):
                            result = recognize_face(die_image)
                            face_results.append({
                                "die": index,
                                "face": result["face"],
                                "confidence": result.get("confidence", 0.0),
                                "status": result["status"],
                                "image": die_image
                            })

                        recognized_vals = [
                            item["face"] for item in face_results if item["face"] is not None
                        ]

                        save_analysis_record(
                            source=f"Image Upload ({uploaded_file.name})",
                            total_dice=len(detected_dice),
                            recognized_faces=recognized_vals
                        )

                        st.session_state["dice_results"] = face_results
                        st.session_state["dice_count"] = len(detected_dice)
                        st.session_state["analysis_complete"] = True

                    except Exception as error:
                        st.error(f"Analysis failed: {error}")

                    finally:
                        if temp_path and Path(temp_path).exists():
                            Path(temp_path).unlink()

            if st.session_state.get("analysis_complete", False):
                results = st.session_state["dice_results"]

                st.divider()
                st.subheader("Analysis Results")

                recognized_faces = [item["face"] for item in results if item["face"] is not None]
                uncertain = len(results) - len(recognized_faces)

                col1, col2, col3 = st.columns(3)
                col1.metric("Dice Detected", st.session_state["dice_count"])
                col2.metric("Faces Recognized", len(recognized_faces))
                col3.metric("Uncertain Faces", uncertain)

                st.divider()
                st.subheader("Individual Dice")

                if results:
                    columns = st.columns(5)
                    for index, item in enumerate(results):
                        with columns[index % 5]:
                            st.image(cv2.cvtColor(item["image"], cv2.COLOR_BGR2RGB), use_container_width=True)
                            st.markdown(f"**Die {item['die']}**")
                            if item["face"] is not None:
                                st.success(f"Face: {item['face']} ({item['confidence']:.2f})")
                            else:
                                st.warning("Uncertain")

                st.divider()
                render_frequency_section(recognized_faces, key_prefix="upload")


# ---------------- DASHBOARD ----------------

elif page == "Dashboard":
    st.header("Dashboard")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Detection Engine", "Ready")
    col2.metric("Face Recognition", "Ready")
    col3.metric("Physics Predictor", "Ready")
    col4.metric("Mobile Live Cam", "Active")

    st.divider()
    history_df = load_analysis_history()

    if not history_df.empty:
        st.subheader("Cumulative Analysis Summary")

        total_sessions = len(history_df)
        total_dice_all = int(history_df["total_dice"].sum())
        total_valid_all = int(history_df["validated_dice"].sum())

        cumulative_counts = {
            face: int(history_df[f"freq_{face}"].sum())
            for face in range(1, 7)
        }

        if total_valid_all > 0:
            max_cnt = max(cumulative_counts.values())
            top_faces = [str(f) for f, c in cumulative_counts.items() if c == max_cnt]
            overall_mode = f"Face {', '.join(top_faces)} ({max_cnt})"
        else:
            overall_mode = "N/A"

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Saved Sessions", total_sessions)
        m2.metric("Total Dice Analyzed", total_dice_all)
        m3.metric("Validated Faces", total_valid_all)
        m4.metric("Overall Most Frequent", overall_mode)

        st.bar_chart({f"Face {face}": cumulative_counts[face] for face in range(1, 7)})

        st.subheader("Recent Analyses")
        st.dataframe(
            history_df[[
                "timestamp", "source", "total_dice", "validated_dice",
                "uncertain_dice", "recognized_values", "most_frequent"
            ]].head(5),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.subheader("Welcome")
        st.write(
            "Open **Live Camera** for continuous 30 FPS multi-dice tracking or **Cup Physics Predictor** "
            "to track an opaque cup in real time and predict 1–6 dice before lifting."
        )


# ---------------- HISTORY ----------------

elif page == "Analysis History":
    st.header("Analysis History")
    history_df = load_analysis_history()

    if history_df.empty:
        st.info("No saved analyses yet.")
    else:
        source_options = ["All"] + sorted(history_df["source"].unique().tolist())
        selected_source = st.selectbox("Filter by Source", source_options)

        filtered_df = (
            history_df
            if selected_source == "All"
            else history_df[history_df["source"] == selected_source]
        )

        h1, h2, h3 = st.columns(3)
        h1.metric("Records Shown", len(filtered_df))
        h2.metric("Total Dice", int(filtered_df["total_dice"].sum()))
        h3.metric("Validated Faces", int(filtered_df["validated_dice"].sum()))

        st.dataframe(filtered_df, use_container_width=True, hide_index=True)

        col_dl, col_clr = st.columns([3, 1])
        with col_dl:
            csv_data = filtered_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download History CSV",
                data=csv_data,
                file_name="dice_analysis_history.csv",
                mime="text/csv"
            )
        with col_clr:
            if st.button("🗑️ Clear History", use_container_width=True):
                if HISTORY_CSV.exists():
                    HISTORY_CSV.unlink()
                st.rerun()


# ---------------- ABOUT ----------------

elif page == "About Project":
    st.header("About AI Dice Analyzer")
    st.write(
        """
        AI Dice Analyzer is a real-time computer vision and 3D rigid-body physics application.

        Main objectives:

        - Real-time 30 FPS mobile and desktop multi-dice tracking and stabilization locking.
        - Opaque-cup live 3D motion tracking and Monte Carlo physics roll prediction (1–6 dice).
        - Face frequency analysis and persistent roll history.
        """
    )
    st.caption("Built using Python, OpenCV, NumPy, and Streamlit.")