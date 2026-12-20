import streamlit as st
import cv2
import numpy as np
import pandas as pd
import sys
import tempfile
import av
import threading
import time
import csv
from datetime import datetime
from pathlib import Path
from collections import Counter
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.dice_detection.dice_detector import detect_dice
from src.dice_detection.live_detector import detect_dice_in_frame
from src.dice_detection.live_tracker import DiceTracker
from src.dice_detection.face_recognizer import recognize_face
from src.physics.cup_shake_predictor import (
    CupMotionTracker,
    predict_roll_from_trajectory,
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


# ---------------- BRIGHTNESS CORRECTION ----------------

def auto_brightness_correction(frame, previous_gamma=1.0):

    if frame is None or frame.size == 0:
        return frame, previous_gamma

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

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

    corrected = cv2.LUT(frame, lookup_table)
    return corrected, gamma


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="AI Dice Analyzer",
    page_icon="🎲",
    layout="wide"
)

st.title("🎲 AI DICE ANALYZER")
st.markdown("### Intelligent Multiple Dice Detection, Tracking, and Physics Prediction")

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Analyze Dice",
        "Live Camera",
        "Cup Physics Predictor",
        "Analysis History",
        "About Project"
    ]
)

st.sidebar.divider()
st.sidebar.subheader("📱 Mobile / Camera Settings")
camera_choice = st.sidebar.radio(
    "Camera Lens",
    ["Rear Camera (Back)", "Front Camera (Selfie)"],
    index=0,
    help="Use Rear Camera when pointing your phone at dice or an opaque cup 1–2 feet away."
)
facing_mode = "environment" if "Rear" in camera_choice else "user"


# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.header("Dashboard")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Detection Engine", "Ready")
    col2.metric("Face Recognition", "Ready")
    col3.metric("Physics Predictor", "Ready")
    col4.metric("Application", "Active")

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
            top_faces = [
                str(f) for f, c in cumulative_counts.items() if c == max_cnt
            ]
            overall_mode = f"Face {', '.join(top_faces)} ({max_cnt})"
        else:
            overall_mode = "N/A"

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Saved Sessions", total_sessions)
        m2.metric("Total Dice Analyzed", total_dice_all)
        m3.metric("Validated Faces", total_valid_all)
        m4.metric("Overall Most Frequent", overall_mode)

        st.bar_chart({
            f"Face {face}": cumulative_counts[face]
            for face in range(1, 7)
        })

        st.subheader("Recent Analyses")
        st.dataframe(
            history_df[[
                "timestamp",
                "source",
                "total_dice",
                "validated_dice",
                "uncertain_dice",
                "recognized_values",
                "most_frequent"
            ]].head(5),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.subheader("Welcome")
        st.write(
            "Analyze multiple dice using computer vision or predict opaque-cup rolls "
            "for 1 to 6 dice using 3D motion tracking and rigid-body physics simulation."
        )
        st.info(
            "No saved analysis history yet. Use **Analyze Dice**, **Live Camera**, "
            "or **Cup Physics Predictor** to run your first analysis."
        )


# ---------------- IMAGE ANALYSIS ----------------

elif page == "Analyze Dice":

    st.header("Dice Board Analysis")

    uploaded_file = st.file_uploader(
        "Upload Dice Board Image",
        type=["jpg", "jpeg", "png"]
    )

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

            if st.button(
                "🔍 Analyze Dice",
                type="primary",
                use_container_width=True
            ):
                temp_path = None

                with st.spinner("Detecting and recognizing dice..."):
                    try:
                        with tempfile.NamedTemporaryFile(
                            suffix=".jpg",
                            delete=False
                        ) as temp_file:
                            temp_file.write(image_bytes)
                            temp_path = temp_file.name

                        detected_dice = detect_dice(temp_path)
                        face_results = []

                        for index, die_image in enumerate(
                            detected_dice,
                            start=1
                        ):
                            result = recognize_face(die_image)
                            face_results.append({
                                "die": index,
                                "face": result["face"],
                                "confidence": result.get("confidence", 0.0),
                                "status": result["status"],
                                "image": die_image
                            })

                        recognized_vals = [
                            item["face"]
                            for item in face_results
                            if item["face"] is not None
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

                recognized_faces = [
                    item["face"]
                    for item in results
                    if item["face"] is not None
                ]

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
                            st.image(
                                cv2.cvtColor(
                                    item["image"],
                                    cv2.COLOR_BGR2RGB
                                ),
                                use_container_width=True
                            )
                            st.markdown(f"**Die {item['die']}**")
                            if item["face"] is not None:
                                st.success(
                                    f"Face: {item['face']} ({item['confidence']:.2f})"
                                )
                            else:
                                st.warning("Uncertain")

                st.divider()
                render_frequency_section(recognized_faces, key_prefix="upload")


# ---------------- LIVE CAMERA ----------------

elif page == "Live Camera":

    st.header("Live Dice Tracking and Recognition")

    st.write(
        "Dice are tracked continuously. Face recognition "
        "runs on a captured frame after the die becomes stable. "
        "Results remain locked until meaningful movement is detected."
    )

    class CameraProcessor(VideoProcessorBase):

        STABLE_FRAME_LIMIT = 3
        STABLE_MOVEMENT_PX = 3.0
        UNLOCK_MOVEMENT_FRAMES = 3

        def __init__(self):

            self.tracker = DiceTracker(
                max_distance=100,
                max_missing=8
            )

            self.lock = threading.Lock()

            self.previous_centers = {}
            self.previous_boxes = {}
            self.stable_frames = {}
            self.face_results = {}

            self.locked_centers = {}
            self.movement_breaks = {}

            self.dice_count = 0
            self.tracked_count = 0
            self.detection_status = "CAMERA STARTING"

            self.reset_requested = False

            self.frame_width = 0
            self.frame_height = 0

            self.fps = 0.0
            self.previous_frame_time = None
            self.exposure_gamma = 1.0

        def get_snapshot(self):
            """Returns a thread-safe copy of current locked live results."""
            with self.lock:
                items = []
                for track_id in sorted(self.face_results.keys()):
                    res = self.face_results[track_id]
                    items.append({
                        "id": track_id,
                        "face": res.get("face"),
                        "confidence": res.get("confidence", 0.0),
                        "status": res.get("status", "UNCERTAIN")
                    })
                return {
                    "dice_count": self.dice_count,
                    "tracked_count": self.tracked_count,
                    "status": self.detection_status,
                    "fps": self.fps,
                    "items": items
                }

        def recv(self, frame):

            image = frame.to_ndarray(format="bgr24")
            image, self.exposure_gamma = auto_brightness_correction(
                image,
                self.exposure_gamma
            )

            self.frame_height, self.frame_width = image.shape[:2]

            current_time = time.perf_counter()

            if self.previous_frame_time is not None:
                elapsed = current_time - self.previous_frame_time
                if elapsed > 0:
                    instant_fps = 1.0 / elapsed
                    if self.fps == 0:
                        self.fps = instant_fps
                    else:
                        self.fps = self.fps * 0.8 + instant_fps * 0.2

            self.previous_frame_time = current_time

            detections = detect_dice_in_frame(image)

            with self.lock:

                if self.reset_requested:
                    self.tracker = DiceTracker(
                        max_distance=100,
                        max_missing=8
                    )
                    self.previous_centers.clear()
                    self.previous_boxes.clear()
                    self.stable_frames.clear()
                    self.face_results.clear()
                    self.locked_centers.clear()
                    self.movement_breaks.clear()
                    self.dice_count = 0
                    self.tracked_count = 0
                    self.reset_requested = False

                tracks = self.tracker.update(detections)

                self.dice_count = len(detections)
                self.detection_status = (
                    "DICE DETECTED"
                    if self.dice_count > 0
                    else "SEARCHING FOR DICE"
                )

                active_track_ids = set(tracks.keys())

                state_dicts = (
                    self.previous_centers,
                    self.previous_boxes,
                    self.stable_frames,
                    self.face_results,
                    self.locked_centers,
                    self.movement_breaks
                )

                for track_id in list(self.previous_centers.keys()):
                    if track_id not in active_track_ids:
                        for state in state_dicts:
                            state.pop(track_id, None)

                for track_id in list(self.face_results.keys()):
                    if track_id not in active_track_ids:
                        for state in state_dicts:
                            state.pop(track_id, None)

                for track_id, track in tracks.items():

                    if track["missing"] > 0:
                        continue

                    x, y, w, h = map(int, track["bbox"])

                    center = (
                        float(track["center"][0]),
                        float(track["center"][1])
                    )

                    x1 = max(0, x)
                    y1 = max(0, y)
                    x2 = min(image.shape[1], x + w)
                    y2 = min(image.shape[0], y + h)

                    if track_id in self.face_results:

                        locked_center = self.locked_centers.get(
                            track_id,
                            center
                        )

                        displacement = (
                            (center[0] - locked_center[0]) ** 2
                            + (center[1] - locked_center[1]) ** 2
                        ) ** 0.5

                        unlock_distance = max(
                            12.0,
                            0.15 * max(w, h)
                        )

                        if displacement > unlock_distance:
                            self.movement_breaks[track_id] = (
                                self.movement_breaks.get(track_id, 0) + 1
                            )
                        else:
                            self.movement_breaks[track_id] = 0

                        if (
                            self.movement_breaks.get(track_id, 0)
                            >= self.UNLOCK_MOVEMENT_FRAMES
                        ):
                            self.face_results.pop(track_id, None)
                            self.locked_centers.pop(track_id, None)
                            self.movement_breaks[track_id] = 0
                            self.stable_frames[track_id] = 0
                            self.previous_centers[track_id] = center
                            self.previous_boxes[track_id] = (w, h)

                    if track_id not in self.face_results:

                        previous = self.previous_centers.get(track_id)
                        previous_box = self.previous_boxes.get(track_id)

                        if previous is None:
                            self.stable_frames[track_id] = 0
                        else:
                            movement = (
                                (center[0] - previous[0]) ** 2
                                + (center[1] - previous[1]) ** 2
                            ) ** 0.5

                            size_stable = True
                            if previous_box is not None:
                                old_w, old_h = previous_box
                                width_change = abs(w - old_w) / max(old_w, 1)
                                height_change = abs(h - old_h) / max(old_h, 1)
                                size_stable = (
                                    width_change <= 0.08
                                    and height_change <= 0.08
                                )

                            if (
                                movement <= self.STABLE_MOVEMENT_PX
                                and size_stable
                            ):
                                self.stable_frames[track_id] = (
                                    self.stable_frames.get(track_id, 0) + 1
                                )
                            else:
                                self.stable_frames[track_id] = 0

                        self.previous_centers[track_id] = center
                        self.previous_boxes[track_id] = (w, h)

                        if (
                            self.stable_frames.get(track_id, 0)
                            >= self.STABLE_FRAME_LIMIT
                        ):
                            if x2 > x1 and y2 > y1:
                                captured_crop = image[y1:y2, x1:x2].copy()

                                if captured_crop.size > 0:
                                    try:
                                        resized_crop = cv2.resize(
                                            captured_crop,
                                            (240, 240),
                                            interpolation=cv2.INTER_AREA
                                        )

                                        debug_dir = ROOT / "results" / "live_crops"
                                        debug_dir.mkdir(parents=True, exist_ok=True)

                                        crop_path = debug_dir / f"die_{track_id}.jpg"
                                        cv2.imwrite(str(crop_path), resized_crop)

                                        result = recognize_face(resized_crop)

                                        self.face_results[track_id] = result
                                        self.locked_centers[track_id] = center
                                        self.movement_breaks[track_id] = 0

                                    except Exception as error:
                                        print(
                                            f"Recognition error for die "
                                            f"{track_id}: {error}"
                                        )
                                        self.face_results[track_id] = {
                                            "face": None,
                                            "confidence": 0.0,
                                            "status": "UNCERTAIN"
                                        }
                                        self.locked_centers[track_id] = center
                                        self.movement_breaks[track_id] = 0

                    label = f"Die ID: {track_id}"
                    box_color = (0, 200, 255)

                    if track_id in self.face_results:
                        face = self.face_results[track_id].get("face")
                        if face is not None:
                            label += f" | Face: {face} | LOCKED"
                            box_color = (0, 255, 0)
                        else:
                            label += " | Uncertain | LOCKED"
                            box_color = (0, 140, 255)
                    elif (
                        self.stable_frames.get(track_id, 0)
                        >= self.STABLE_FRAME_LIMIT
                    ):
                        label += " | Capturing"
                    else:
                        label += (
                            f" | Stabilizing "
                            f"{self.stable_frames.get(track_id, 0)}"
                            f"/{self.STABLE_FRAME_LIMIT}"
                        )

                    cv2.rectangle(
                        image,
                        (x1, y1),
                        (x2, y2),
                        box_color,
                        2
                    )

                    cv2.putText(
                        image,
                        label,
                        (x1, max(25, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        box_color,
                        2
                    )

                recognized_faces = [
                    result["face"]
                    for result in self.face_results.values()
                    if result.get("face") is not None
                ]

                frequencies = Counter(recognized_faces)

                self.tracked_count = sum(
                    1
                    for track in tracks.values()
                    if track["missing"] == 0
                )

                recognized_count = len(recognized_faces)

                if frequencies:
                    highest_frequency = max(frequencies.values())
                    most_frequent_faces = [
                        face
                        for face, count in frequencies.items()
                        if count == highest_frequency
                    ]
                    most_frequent_text = (
                        "Most frequent: "
                        + ", ".join(map(str, sorted(most_frequent_faces)))
                    )
                else:
                    most_frequent_text = "Most frequent: Waiting..."

                overlay_items = [
                    (
                        f"Dice detected: {self.dice_count}",
                        (20, 35),
                        0.7,
                        (0, 255, 255)
                    ),
                    (
                        f"Tracked dice: {self.tracked_count}",
                        (20, 70),
                        0.7,
                        (255, 255, 0)
                    ),
                    (
                        f"Recognized faces: {recognized_count}",
                        (20, 105),
                        0.7,
                        (0, 255, 0)
                    ),
                    (
                        "Face frequency: " + " | ".join(
                            f"{face}:{frequencies.get(face, 0)}"
                            for face in range(1, 7)
                        ),
                        (20, 140),
                        0.55,
                        (255, 255, 255)
                    ),
                    (
                        most_frequent_text,
                        (20, 175),
                        0.65,
                        (0, 255, 0)
                    ),
                    (
                        f"Resolution: {self.frame_width}x{self.frame_height}",
                        (20, 210),
                        0.6,
                        (255, 200, 0)
                    ),
                    (
                        self.detection_status,
                        (20, 245),
                        0.7,
                        (0, 255, 0) if self.dice_count > 0 else (0, 0, 255)
                    ),
                    (
                        f"Processing FPS: {self.fps:.1f}",
                        (20, 280),
                        0.7,
                        (255, 200, 0)
                    ),
                    (
                        f"Brightness correction: {self.exposure_gamma:.2f}",
                        (20, 315),
                        0.6,
                        (255, 200, 0)
                    ),
                ]

                for overlay_text, position, scale, color in overlay_items:
                    cv2.putText(
                        image,
                        overlay_text,
                        position,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        scale,
                        color,
                        2
                    )

            return av.VideoFrame.from_ndarray(image, format="bgr24")

    ctx = webrtc_streamer(
        key=f"dice-live-recognition-{facing_mode}",
        video_processor_factory=CameraProcessor,
        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        },
        media_stream_constraints={
            "video": {
                "facingMode": facing_mode,
                "width": {"ideal": 640},
                "height": {"ideal": 480},
                "frameRate": {"ideal": 15, "max": 15}
            },
            "audio": False
        },
        async_processing=True
    )

    st.divider()
    st.subheader("Camera Controls & Live Roll Snapshot")

    ctrl1, ctrl2, ctrl3 = st.columns(3)

    with ctrl1:
        if st.button(
            "🔄 Reset Tracking",
            type="secondary",
            use_container_width=True
        ):
            if ctx.video_processor is not None:
                with ctx.video_processor.lock:
                    ctx.video_processor.reset_requested = True
                st.success("Tracking reset requested.")
            else:
                st.warning("Start the camera first.")

    with ctrl2:
        if st.button(
            "📊 Refresh Live Summary",
            use_container_width=True
        ):
            if ctx.video_processor is not None:
                st.session_state["live_snapshot"] = (
                    ctx.video_processor.get_snapshot()
                )
            else:
                st.warning("Start the camera first.")

    with ctrl3:
        if st.button(
            "💾 Save Roll to History",
            type="primary",
            use_container_width=True
        ):
            if ctx.video_processor is not None:
                snap = ctx.video_processor.get_snapshot()
                st.session_state["live_snapshot"] = snap
                items = snap["items"]
                if items:
                    valid_faces = [
                        d["face"] for d in items if d["face"] is not None
                    ]
                    save_analysis_record(
                        source="Live Camera",
                        total_dice=len(items),
                        recognized_faces=valid_faces
                    )
                    st.success(
                        f"Saved roll ({len(valid_faces)} validated, "
                        f"{len(items) - len(valid_faces)} uncertain) to history!"
                    )
                else:
                    st.warning("No locked dice yet. Wait until dice stabilize.")
            else:
                st.warning("Start the camera first.")

    snapshot = st.session_state.get("live_snapshot")
    if snapshot is not None:
        st.divider()
        st.subheader("Latest Live Session Snapshot")

        items = snapshot["items"]
        valid_faces = [d["face"] for d in items if d["face"] is not None]
        uncertain_cnt = len(items) - len(valid_faces)

        s1, s2, s3 = st.columns(3)
        s1.metric("Locked Dice", len(items))
        s2.metric("Validated Faces", len(valid_faces))
        s3.metric("Uncertain Faces", uncertain_cnt)

        if items:
            cols = st.columns(min(5, max(1, len(items))))
            for idx, item in enumerate(items):
                with cols[idx % len(cols)]:
                    st.markdown(f"**Die ID: {item['id']}**")
                    if item["face"] is not None:
                        st.success(
                            f"Face: {item['face']} ({item['confidence']:.2f})"
                        )
                    else:
                        st.warning("Uncertain")

            render_frequency_section(valid_faces, key_prefix="live")


# ---------------- CUP PHYSICS PREDICTOR ----------------

elif page == "Cup Physics Predictor":

    st.header("🔮 Opaque Cup Physics Predictor (1–6 Dice)")
    st.write(
        "Predict the common pip count, face combination, and total sum inside an opaque cup "
        "for 1 to 6 dice from 1–2 feet away."
    )

    with st.expander("⚙️ Physical Cup & Camera Calibration (1–2 Feet)", expanded=False):
        cal1, cal2, cal3 = st.columns(3)
        cup_diameter_cm = cal1.number_input(
            "Cup Outer Diameter (cm)", min_value=5.0, max_value=16.0, value=8.5, step=0.5
        )
        focal_length_px = cal2.number_input(
            "Camera Focal Length (px)", min_value=300.0, max_value=1500.0, value=650.0, step=25.0
        )
        num_sims = cal3.slider(
            "Monte Carlo Rollouts", min_value=10, max_value=100, value=40, step=10
        )

    class CupShakeProcessor(VideoProcessorBase):
        def __init__(self):
            self.lock = threading.Lock()
            self.tracker = CupMotionTracker(
                cup_diameter_m=cup_diameter_cm / 100.0,
                focal_length_px=focal_length_px,
            )
            self.mode = "IDLE"
            self.initial_faces = [1]
            self.verified_faces = []
            self.calibrate_requested = False
            self.reset_requested = False
            self.start_time = None
            self.exposure_gamma = 1.0

        def get_state(self):
            with self.lock:
                return {
                    "mode": self.mode,
                    "initial_faces": list(self.initial_faces),
                    "verified_faces": list(self.verified_faces),
                    "trajectory": list(self.tracker.trajectory),
                    "has_color": self.tracker.reference_hsv is not None,
                }

        def recv(self, frame):
            image = frame.to_ndarray(format="bgr24")
            image, self.exposure_gamma = auto_brightness_correction(
                image, self.exposure_gamma
            )
            h, w = image.shape[:2]

            with self.lock:
                if self.reset_requested:
                    self.tracker = CupMotionTracker(
                        cup_diameter_m=cup_diameter_cm / 100.0,
                        focal_length_px=focal_length_px,
                    )
                    self.mode = "IDLE"
                    self.verified_faces = []
                    self.start_time = None
                    self.reset_requested = False

                roi_w, roi_h = int(w * 0.22), int(h * 0.32)
                rx1, ry1 = (w - roi_w) // 2, (h - roi_h) // 2

                if self.calibrate_requested:
                    self.tracker.calibrate_cup_color(image, (rx1, ry1, roi_w, roi_h))
                    self.calibrate_requested = False

                if self.mode in ("PRE_SHAKE", "POST_LIFT"):
                    detections = sorted(detect_dice_in_frame(image), key=lambda b: b[0])[:6]
                    scanned = []
                    for (dx, dy, dw, dh) in detections:
                        crop = image[max(0, dy):min(h, dy + dh), max(0, dx):min(w, dx + dw)]
                        res = recognize_face(crop)
                        cv2.rectangle(image, (dx, dy), (dx + dw, dy + dh), (0, 255, 0), 2)
                        if res.get("status") == "VALIDATED" and res.get("face") is not None:
                            face_val = int(res["face"])
                            scanned.append(face_val)
                            cv2.putText(
                                image,
                                f"Face: {face_val}",
                                (dx, max(25, dy - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.65,
                                (0, 255, 0),
                                2,
                            )
                    if scanned:
                        if self.mode == "PRE_SHAKE":
                            self.initial_faces = scanned
                        else:
                            self.verified_faces = scanned

                elif self.mode == "TRACKING_SHAKE":
                    now = time.perf_counter()
                    if self.start_time is None:
                        self.start_time = now
                    pose = self.tracker.track_frame(image, now - self.start_time)
                    if pose is not None:
                        bx, by, bw, bh = pose["bbox"]
                        z_cm = pose["pos"][1] * 100.0
                        cv2.rectangle(image, (bx, by), (bx + bw, by + bh), (255, 180, 0), 2)
                        cv2.putText(
                            image,
                            f"Cup Tracked | Dist: {z_cm:.1f} cm | Pts: {len(self.tracker.trajectory)}",
                            (bx, max(25, by - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (255, 180, 0),
                            2,
                        )
                else:
                    cv2.rectangle(image, (rx1, ry1), (rx1 + roi_w, ry1 + roi_h), (200, 200, 200), 1)

                faces_label = ", ".join(map(str, self.initial_faces))
                cv2.putText(
                    image,
                    f"Stage: {self.mode} | Dice ({len(self.initial_faces)}): [{faces_label}]",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                )

            return av.VideoFrame.from_ndarray(image, format="bgr24")

    ctx_phys = webrtc_streamer(
        key=f"cup-physics-predictor-{facing_mode}",
        video_processor_factory=CupShakeProcessor,
        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        },
        media_stream_constraints={
            "video": {
                "facingMode": facing_mode,
                "width": {"ideal": 640},
                "height": {"ideal": 480},
                "frameRate": {"ideal": 30, "max": 30},
            },
            "audio": False,
        },
        async_processing=True,
    )

    st.divider()
    st.subheader("Dice Setup (Min 1 – Max 6 Dice)")

    setup_col1, setup_col2 = st.columns([1, 2])
    with setup_col1:
        dice_count_input = st.number_input(
            "Number of Dice in Cup (1–6)", min_value=1, max_value=6, value=2, step=1
        )
    with setup_col2:
        detected_init = (
            ctx_phys.video_processor.get_state()["initial_faces"]
            if ctx_phys.video_processor
            else [1] * int(dice_count_input)
        )
        default_faces_str = ", ".join(
            map(str, (detected_init + [1] * 6)[: int(dice_count_input)])
        )
        manual_faces_str = st.text_input(
            "Starting Top Faces (auto-filled by Step 1 or edit manually)",
            value=default_faces_str,
        )

    def _parse_active_faces(raw_text, count):
        vals = []
        for tok in raw_text.replace(",", " ").split():
            if tok.isdigit() and 1 <= int(tok) <= 6:
                vals.append(int(tok))
        while len(vals) < count:
            vals.append(1)
        return vals[:count]

    active_initial_faces = _parse_active_faces(manual_faces_str, int(dice_count_input))

    st.subheader("4-Step Prediction Workflow")
    b1, b2, b3, b4, b5 = st.columns(5)

    with b1:
        if st.button("1️⃣ Scan Initial Dice", use_container_width=True):
            if ctx_phys.video_processor:
                with ctx_phys.video_processor.lock:
                    ctx_phys.video_processor.mode = "PRE_SHAKE"
            else:
                st.warning("Start the camera first.")

    with b2:
        if st.button("🎨 Calibrate Cup Color", use_container_width=True):
            if ctx_phys.video_processor:
                with ctx_phys.video_processor.lock:
                    ctx_phys.video_processor.calibrate_requested = True
            else:
                st.warning("Start the camera first.")

    with b3:
        if st.button("2️⃣ Start Shake Tracking", type="primary", use_container_width=True):
            if ctx_phys.video_processor:
                with ctx_phys.video_processor.lock:
                    ctx_phys.video_processor.initial_faces = active_initial_faces
                    ctx_phys.video_processor.tracker.trajectory.clear()
                    ctx_phys.video_processor.start_time = None
                    ctx_phys.video_processor.mode = "TRACKING_SHAKE"
            else:
                st.warning("Start the camera first.")

    with b4:
        if st.button("3️⃣ Predict Before Lift", type="primary", use_container_width=True):
            if ctx_phys.video_processor:
                with ctx_phys.video_processor.lock:
                    ctx_phys.video_processor.mode = "IDLE"
                state = ctx_phys.video_processor.get_state()
                pred = predict_roll_from_trajectory(
                    trajectory=state["trajectory"],
                    initial_top_faces=active_initial_faces,
                    num_simulations=num_sims,
                )
                st.session_state["physics_prediction"] = pred
                st.session_state["physics_initial"] = active_initial_faces
            else:
                st.warning("Start the camera first.")

    with b5:
        if st.button("4️⃣ Lift & Verify", use_container_width=True):
            if ctx_phys.video_processor:
                with ctx_phys.video_processor.lock:
                    ctx_phys.video_processor.mode = "POST_LIFT"
            else:
                st.warning("Start the camera first.")

    pred_result = st.session_state.get("physics_prediction")
    if pred_result is not None:
        st.divider()
        st.subheader(
            f"Physics Simulation Output ({pred_result['dice_count']} Dice — Before Lifting Cup)"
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

        if ctx_phys.video_processor:
            latest = ctx_phys.video_processor.get_state()
            actual_list = sorted(latest["verified_faces"])
            if actual_list:
                actual_common = Counter(actual_list).most_common(1)[0][0]
                st.info(
                    f"**Actual Lifted Dice ({len(actual_list)}):** {actual_list} | "
                    f"**Actual Most Common Pip:** Face {actual_common} | "
                    f"**Actual Total Sum:** {sum(actual_list)}"
                )

                if st.button("💾 Save Verified Multi-Die Roll to History"):
                    save_analysis_record(
                        source=f"Cup Physics Predictor ({len(actual_list)} Dice)",
                        total_dice=len(actual_list),
                        recognized_faces=actual_list,
                    )
                    st.success("Saved verified multi-die roll to analysis_history.csv!")


# ---------------- HISTORY ----------------

elif page == "Analysis History":

    st.header("Analysis History")

    history_df = load_analysis_history()

    if history_df.empty:
        st.info(
            "No saved analyses yet. Run an analysis in **Analyze Dice**, **Live Camera**, "
            "or **Cup Physics Predictor**."
        )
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

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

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
        AI Dice Analyzer is a computer vision and rigid-body physics application.

        Main objectives:

        - Multiple dice detection.
        - Dice face recognition.
        - Live camera tracking.
        - Opaque-cup 3D motion tracking and Monte Carlo physics roll prediction (1–6 dice).
        - Face frequency analysis and identification of the most frequent face.
        - Persistent roll history and statistics.
        """
    )

    st.caption(
        "Built using Python, OpenCV, NumPy, and Streamlit."
    )