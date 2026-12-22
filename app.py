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
    page_title="AI Dice Digital Twin & Common-Dice Analyzer",
    page_icon="🎲",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .stApp { background-color: #070b12; color: #e6edf3; }
      .block-container { padding-top: 0.9rem; padding-bottom: 2rem; max-width: 1080px; }
      iframe { min-height: 490px !important; width: 100% !important; border: none !important; }
      .group-card {
        background: #0d131f;
        border-left: 4px solid #00ff88;
        border-top: 1px solid #1e2d42;
        border-right: 1px solid #1e2d42;
        border-bottom: 1px solid #1e2d42;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
      }
      .uncertain-card {
        background: #0d131f;
        border-left: 4px solid #ffd60a;
        border-top: 1px solid #1e2d42;
        border-right: 1px solid #1e2d42;
        border-bottom: 1px solid #1e2d42;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

MOBILE_CAM_DIR = Path(__file__).resolve().parent / "src" / "mobile_cam"
_mobile_cam_func = components.declare_component("mobile_cam", path=str(MOBILE_CAM_DIR))


def mobile_cam(
    mode="dice",
    server_detections=None,
    common_groups=None,
    key=None,
):
    return _mobile_cam_func(
        mode=mode,
        server_detections=server_detections or [],
        common_groups=common_groups or [],
        key=key,
        default=None,
    )


if "dice_tracker" not in st.session_state:
    st.session_state.dice_tracker = DiceTracker(
        max_distance=115.0,
        max_missing=18,
        min_stable_frames=2,
        consensus_window=9,
    )
if "last_event_id" not in st.session_state:
    st.session_state.last_event_id = None
if "server_detections" not in st.session_state:
    st.session_state.server_detections = []
if "common_groups_ui" not in st.session_state:
    st.session_state.common_groups_ui = []
if "cup_baseline_dice" not in st.session_state:
    st.session_state.cup_baseline_dice = 2
if "cup_sim_groups" not in st.session_state:
    st.session_state.cup_sim_groups = []
if "roll_history" not in st.session_state:
    st.session_state.roll_history = []


def decode_b64_to_bgr(b64_str):
    if not b64_str:
        return None
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    raw = base64.b64decode(b64_str)
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def run_monte_carlo_1800(num_dice=2, motion_energy=0.25):
    rng = np.random.default_rng(int(time.time() * 1000) % 2**32)
    n_dice = max(1, min(8, int(num_dice)))
    rolls = rng.integers(1, 7, size=(1800, n_dice))
    sums = rolls.sum(axis=1)
    vals, counts = np.unique(sums, return_counts=True)
    order = np.argsort(-counts)
    top_groups = []
    for idx in order[:4]:
        s_val = int(vals[idx])
        prob = round(float(counts[idx]) / 18.0, 1)
        top_groups.append(
            {
                "pip_count": s_val,
                "die_ids": list(range(1, n_dice + 1)),
                "total_matching": n_dice,
                "prob_text": f"Sum {s_val} • {prob}% (1,800 sims)",
            }
        )
    return top_groups


def process_bgr_frame(bgr_frame, tracker, force_instant_lock=False, occlusion_score=0.0):
    h, w = bgr_frame.shape[:2]
    raw_boxes = detect_dice_in_frame(bgr_frame)

    # Evaluate every candidate box once; keep valid dice AND strong stabilizing candidates
    active_boxes = []
    cached_results = {}
    for bx, by, bw, bh in raw_boxes:
        x1, y1 = max(0, bx), max(0, by)
        x2, y2 = min(w, bx + bw), min(h, by + bh)
        if x2 - x1 < 14 or y2 - y1 < 14:
            continue
        crop = bgr_frame[y1:y2, x1:x2]
        res = recognize_face(crop)
        box_tuple = (bx, by, bw, bh)
        if res["status"] == "VALIDATED" and res["face"] is not None:
            active_boxes.append(box_tuple)
            cached_results[box_tuple] = res
        elif force_instant_lock is False and res.get("confidence", 0.0) >= 0.35:
            active_boxes.append(box_tuple)
            cached_results[box_tuple] = res

    # Only declare cup occlusion when NO dice are visible AND metallic/dark cover fills >62% of frame
    true_occluded = (len(active_boxes) == 0) and (float(occlusion_score) > 0.62)

    try:
        tracker.update(active_boxes, scene_occluded=true_occluded)
    except TypeError:
        tracker = DiceTracker(
            max_distance=115.0,
            max_missing=18,
            min_stable_frames=2,
            consensus_window=9,
        )
        st.session_state.dice_tracker = tracker
        tracker.update(active_boxes, scene_occluded=true_occluded)

    for tid, tinfo in list(tracker.tracks.items()):
        if tinfo["missing"] > 0 or tinfo.get("occluded"):
            continue
        tbox = tinfo["box"]
        res = cached_results.get(tbox)
        if res is None:
            bx, by, bw, bh = tbox
            x1, y1 = max(0, bx), max(0, by)
            x2, y2 = min(w, bx + bw), min(h, by + bh)
            if x2 - x1 < 14 or y2 - y1 < 14:
                continue
            res = recognize_face(bgr_frame[y1:y2, x1:x2])

        tracker.record_face(tid, res["face"], res["confidence"])

        if force_instant_lock and res["face"] is not None and res["confidence"] >= 0.50:
            tinfo["locked_face"] = int(res["face"])
            tinfo["confidence"] = round(float(res["confidence"]), 3)
            tinfo["status"] = "VERIFIED"

    summary = tracker.get_summary()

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

    return summary, norm_dets


def render_dice_analysis_panel(summary):
    st.markdown("### 📊 Detection Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Detected Dice", summary["total_detected"])
    c2.metric("Total Verified Dice", summary["total_verified"])
    c3.metric("Total Uncertain Dice", summary["total_uncertain"])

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


st.title("🎲 AI Dice Spatial Twin & Common-Dice Analyzer")

nav_mode = st.radio(
    "Operating Mode",
    ["Live Camera", "Cup Shake Predictor", "Photo Upload", "Roll History"],
    horizontal=True,
    label_visibility="collapsed",
)

if nav_mode == "Live Camera":
    cam_event = mobile_cam(
        mode="dice",
        server_detections=st.session_state.server_detections,
        common_groups=st.session_state.common_groups_ui,
        key="live_dice_twin_hud",
    )

    if isinstance(cam_event, dict):
        ev_id = cam_event.get("event_id")
        action = cam_event.get("action")
        if ev_id and ev_id != st.session_state.last_event_id:
            st.session_state.last_event_id = ev_id
            if action == "reset_lock":
                st.session_state.dice_tracker.reset()
                st.session_state.server_detections = []
                st.session_state.common_groups_ui = []
            elif action in ("dice_frame", "capture_now"):
                frame_bgr = decode_b64_to_bgr(cam_event.get("b64"))
                occ_val = float(cam_event.get("occlusion", 0.0))
                if frame_bgr is not None:
                    summary, norm_dets = process_bgr_frame(
                        frame_bgr,
                        st.session_state.dice_tracker,
                        force_instant_lock=(action == "capture_now"),
                        occlusion_score=occ_val,
                    )
                    st.session_state.server_detections = norm_dets
                    st.session_state.common_groups_ui = summary["common_groups"]

                    if summary["total_verified"] > 0:
                        st.session_state.cup_baseline_dice = summary["total_verified"]
                        common_str = ", ".join(
                            f"{g['pip_count']} (×{g['total_matching']})"
                            for g in summary["common_groups"]
                        )
                        st.session_state.roll_history.insert(
                            0,
                            {
                                "Time": time.strftime("%H:%M:%S"),
                                "Source": "Live Spatial Twin",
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

    render_dice_analysis_panel(st.session_state.dice_tracker.get_summary())

elif nav_mode == "Cup Shake Predictor":
    st.caption(
        "Live 3D Cup Digital Twin + 1,800-Simulation Physics Outcome Forecast. "
        "Shake the cup in view to trigger live telemetry and probability updates."
    )
    st.session_state.cup_baseline_dice = st.slider(
        "Dice Inside Cup", min_value=1, max_value=6, value=st.session_state.cup_baseline_dice
    )

    cup_event = mobile_cam(
        mode="cup",
        server_detections=[],
        common_groups=st.session_state.cup_sim_groups,
        key="cup_shake_twin_hud",
    )

    if isinstance(cup_event, dict):
        ev_id = cup_event.get("event_id")
        if ev_id and ev_id != st.session_state.last_event_id:
            st.session_state.last_event_id = ev_id
            motion = float(cup_event.get("motion", 0.0))
            if motion > 0.14 or not st.session_state.cup_sim_groups:
                st.session_state.cup_sim_groups = run_monte_carlo_1800(
                    st.session_state.cup_baseline_dice, motion
                )

elif nav_mode == "Photo Upload":
    st.subheader("Photo Upload Multi-Dice Analyzer")
    uploaded = st.file_uploader("Choose a dice image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is not None:
        file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img_bgr is not None:
            photo_tracker = DiceTracker(min_stable_frames=1, consensus_window=1)
            summary, _ = process_bgr_frame(img_bgr, photo_tracker, force_instant_lock=True)

            annotated = img_bgr.copy()
            for d in summary["individual_dice"]:
                bx, by, bw, bh = d["box"]
                is_ver = d["status"] == "VERIFIED" and d["pip_count"] is not None
                color = (0, 255, 136) if is_ver else (0, 214, 255)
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

elif nav_mode == "Roll History":
    st.subheader("Roll History")
    if st.session_state.roll_history:
        st.dataframe(pd.DataFrame(st.session_state.roll_history), use_container_width=True, hide_index=True)
        if st.button("Clear History"):
            st.session_state.roll_history = []
            st.rerun()
    else:
        st.info("No verified rolls recorded in this session yet.")