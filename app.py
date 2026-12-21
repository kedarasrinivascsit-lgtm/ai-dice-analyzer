import base64
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.dice_detection.live_detector import detect_dice_in_frame
from src.dice_detection.face_recognizer import recognize_face
from src.dice_detection.live_tracker import DiceTracker

st.set_page_config(
    page_title="AI Dice Recognition & Outcome Analyzer",
    page_icon="🎲",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .stApp { background-color: #0e1117; color: #fafafa; }
      .block-container { padding-top: 1.1rem; padding-bottom: 2rem; max-width: 720px; }
      .summary-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
      }
      .group-card {
        background: #161b22;
        border-left: 4px solid #00ff66;
        border-top: 1px solid #30363d;
        border-right: 1px solid #30363d;
        border-bottom: 1px solid #30363d;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
      }
      .uncertain-card {
        background: #161b22;
        border-left: 4px solid #ffd60a;
        border-top: 1px solid #30363d;
        border-right: 1px solid #30363d;
        border-bottom: 1px solid #30363d;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# Declare custom mobile camera component
MOBILE_CAM_DIR = Path(__file__).resolve().parent / "src" / "mobile_cam"
_mobile_cam_func = components.declare_component("mobile_cam", path=str(MOBILE_CAM_DIR))


def mobile_cam(
    mode="dice",
    server_detections=None,
    common_face="",
    cup_diameter_cm=8.5,
    focal_length_px=500.0,
    key=None,
):
    return _mobile_cam_func(
        mode=mode,
        server_detections=server_detections or [],
        common_face=common_face,
        cup_diameter_cm=cup_diameter_cm,
        focal_length_px=focal_length_px,
        key=key,
        default=None,
    )


# Session state initialization
if "dice_tracker" not in st.session_state:
    st.session_state.dice_tracker = DiceTracker(
        max_distance=95.0,
        max_missing=8,
        min_stable_frames=1,
        consensus_window=9,
    )
if "last_event_id" not in st.session_state:
    st.session_state.last_event_id = None
if "server_detections" not in st.session_state:
    st.session_state.server_detections = []
if "common_face_text" not in st.session_state:
    st.session_state.common_face_text = ""
if "roll_history" not in st.session_state:
    st.session_state.roll_history = []


def decode_b64_to_bgr(b64_str):
    if not b64_str:
        return None
    raw = base64.b64decode(b64_str)
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def process_bgr_frame(bgr_frame, tracker, single_shot=False):
    """
    Runs multi-dice detection, Hungarian ID tracking, top-face pip recognition,
    and multi-frame consensus update on a BGR frame.
    """
    h, w = bgr_frame.shape[:2]
    boxes = detect_dice_in_frame(bgr_frame)
    tracker.update(boxes)

    for tid, tinfo in list(tracker.tracks.items()):
        if tinfo["missing"] > 0:
            continue
        bx, by, bw, bh = tinfo["box"]
        x1 = max(0, bx)
        y1 = max(0, by)
        x2 = min(w, bx + bw)
        y2 = min(h, by + bh)
        if x2 - x1 < 12 or y2 - y1 < 12:
            continue

        crop = bgr_frame[y1:y2, x1:x2]
        res = recognize_face(crop)
        tracker.record_face(tid, res["face"], res["confidence"])

        # For single static photos, allow immediate verification if confidence >= 0.65
        if single_shot and res["face"] is not None and res["confidence"] >= 0.65:
            tinfo["locked_face"] = int(res["face"])
            tinfo["confidence"] = round(float(res["confidence"]), 3)
            tinfo["status"] = "VERIFIED"

    summary = tracker.get_summary()

    # Format normalized detections for mobile_cam overlay
    norm_dets = []
    for item in summary["individual_dice"]:
        bx, by, bw, bh = item["box"]
        norm_dets.append(
            {
                "id": item["id"],
                "x": round(bx / float(max(w, 1)), 4),
                "y": round(by / float(max(h, 1)), 4),
                "w": round(bw / float(max(w, 1)), 4),
                "h": round(bh / float(max(h, 1)), 4),
                "face": item["pip_count"] if item["status"] == "VERIFIED" else None,
                "status": item["status"],
            }
        )

    common_parts = [
        f"{g['pip_count']} (×{g['total_matching']})" if g["total_matching"] > 1 else f"{g['pip_count']}"
        for g in summary["common_groups"]
    ]
    common_str = ", ".join(common_parts)
    return summary, norm_dets, common_str


def render_dice_analysis_panel(summary):
    """
    Renders Section 9 Required Final User Interface:
    - B. Detection Summary
    - C. Individual Dice Results
    - D. Common-Dice Groups
    - E. Uncertain Dice
    """
    st.markdown("### 📊 Detection Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Detected Dice", summary["total_detected"])
    c2.metric("Total Verified Dice", summary["total_verified"])
    c3.metric("Total Uncertain Dice", summary["total_uncertain"])

    # D. Common-Dice Groups
    st.markdown("### 🎯 Common-Dice Groups")
    if summary["common_groups"]:
        for idx, grp in enumerate(summary["common_groups"], start=1):
            ids_formatted = ", ".join(f"Die #{did}" for did in grp["die_ids"])
            st.markdown(
                f"""
                <div class="group-card">
                  <strong>GROUP {idx} — PIP COUNT: {grp['pip_count']}</strong><br/>
                  <span>Matching Dice: <strong>{ids_formatted}</strong></span><br/>
                  <span>Total Matching Dice: <strong>{grp['total_matching']}</strong></span>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("No verified common-dice groups yet. Hold dice steady in view to lock pip counts.")

    # C. Individual Dice Results
    st.markdown("### 🎲 Individual Dice Results")
    verified_rows = [
        {
            "Die ID": f"#{d['id']}",
            "Pip Count": d["pip_count"],
            "Confidence": f"{d['confidence']:.2f}",
            "Status": d["status"],
        }
        for d in summary["individual_dice"]
        if d["status"] == "VERIFIED" and d["pip_count"] is not None
    ]
    if verified_rows:
        st.dataframe(pd.DataFrame(verified_rows), use_container_width=True, hide_index=True)
    else:
        st.caption("Awaiting multi-frame pip consensus for detected dice.")

    # E. Uncertain Dice (Separated from verified groups)
    uncertain_list = [
        d for d in summary["individual_dice"] if d["status"] != "VERIFIED" or d["pip_count"] is None
    ]
    if uncertain_list:
        st.markdown("### ⚠️ Uncertain / Stabilizing Dice")
        for d in uncertain_list:
            st.markdown(
                f"""
                <div class="uncertain-card">
                  <strong>Die #{d['id']}</strong> — Status: <strong>{d['status']}</strong>
                  (Excluded from Common-Dice Groups until stabilized)
                </div>
                """,
                unsafe_allow_html=True,
            )


# ---- MAIN APPLICATION HEADER ----
st.title("🎲 AI Dice Recognition & Outcome Analyzer")

# ---- MAIN NAVIGATION – FOUR OPERATING MODES ----
nav_mode = st.radio(
    "Operating Mode",
    ["Live Camera", "Cup Shake Predictor", "Photo Upload", "Roll History"],
    horizontal=True,
    label_visibility="collapsed",
)

if nav_mode == "Live Camera":
    st.subheader("Live Multi-Dice Tracking")
    st.caption(
        "Boxes stay yellow while stabilizing, then turn green (#1 Face: X LOCKED) "
        "once multi-mask OpenCV consensus confirms the top face."
    )

    cam_event = mobile_cam(
        mode="dice",
        server_detections=st.session_state.server_detections,
        common_face=st.session_state.common_face_text,
        key="live_dice_cam",
    )

    if isinstance(cam_event, dict):
        ev_id = cam_event.get("event_id")
        action = cam_event.get("action")
        if ev_id and ev_id != st.session_state.last_event_id:
            st.session_state.last_event_id = ev_id
            if action == "dice_frame":
                frame_bgr = decode_b64_to_bgr(cam_event.get("b64"))
                if frame_bgr is not None:
                    summary, norm_dets, common_str = process_bgr_frame(
                        frame_bgr, st.session_state.dice_tracker, single_shot=False
                    )
                    st.session_state.server_detections = norm_dets
                    st.session_state.common_face_text = common_str

                    if summary["total_verified"] > 0:
                        st.session_state.roll_history.insert(
                            0,
                            {
                                "Time": time.strftime("%H:%M:%S"),
                                "Source": "Live Camera",
                                "Verified Dice": summary["total_verified"],
                                "Pip Values": [
                                    d["pip_count"]
                                    for d in summary["individual_dice"]
                                    if d["status"] == "VERIFIED"
                                ],
                                "Common Groups": common_str,
                            },
                        )
                        st.session_state.roll_history = st.session_state.roll_history[:30]

    live_summary = st.session_state.dice_tracker.get_summary()
    render_dice_analysis_panel(live_summary)

elif nav_mode == "Photo Upload":
    st.subheader("Photo Upload Multi-Dice Analyzer")
    st.caption("Upload a clear photo containing 1 to 12+ dice to detect, verify, and group all matching pip counts.")

    uploaded = st.file_uploader("Choose a dice image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is not None:
        file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img_bgr is not None:
            photo_tracker = DiceTracker(min_stable_frames=1, consensus_window=1)
            summary, _, common_str = process_bgr_frame(img_bgr, photo_tracker, single_shot=True)

            annotated = img_bgr.copy()
            for d in summary["individual_dice"]:
                bx, by, bw, bh = d["box"]
                is_ver = d["status"] == "VERIFIED" and d["pip_count"] is not None
                color = (0, 255, 102) if is_ver else (0, 214, 255)
                cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), color, 3)
                lbl = f"#{d['id']} Face: {d['pip_count']}" if is_ver else f"#{d['id']} Uncertain"
                cv2.putText(
                    annotated,
                    lbl,
                    (bx, max(22, by - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                    cv2.LINE_AA,
                )

            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
            render_dice_analysis_panel(summary)

elif nav_mode == "Cup Shake Predictor":
    st.subheader("Cup Shake Predictor")
    st.caption("Scan initial dice, calibrate cup color, track live shake motion, and predict before lift.")
    mobile_cam(mode="cup", key="cup_shake_cam")

elif nav_mode == "Roll History":
    st.subheader("Roll History")
    if st.session_state.roll_history:
        st.dataframe(pd.DataFrame(st.session_state.roll_history), use_container_width=True, hide_index=True)
        if st.button("Clear History"):
            st.session_state.roll_history = []
            st.rerun()
    else:
        st.info("No verified rolls recorded in this session yet.")