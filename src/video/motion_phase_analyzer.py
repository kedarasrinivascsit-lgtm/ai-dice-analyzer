
import cv2
import json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

VIDEO_FILE = ROOT / "data" / "raw" / "synthetic_test.mp4"
OUTPUT_FILE = ROOT / "results" / "motion_phases.json"


def analyze_motion_phases():

    if not VIDEO_FILE.is_file():
        print("Video not found:", VIDEO_FILE)
        return

    capture = cv2.VideoCapture(str(VIDEO_FILE))

    if not capture.isOpened():
        print("Could not open video.")
        return

    previous = None
    motion_values = []
    frame_number = 0

    while True:

        success, frame = capture.read()

        if not success:
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.resize(gray, (320, 240))

        if previous is not None:

            difference = cv2.absdiff(
                previous,
                gray
            )

            motion = float(difference.mean())

            motion_values.append({
                "frame": frame_number,
                "motion": motion
            })

        previous = gray
        frame_number += 1

    capture.release()

    if not motion_values:
        print("No motion data available.")
        return

    values = np.array([
        item["motion"] for item in motion_values
    ])

    low_threshold = float(np.percentile(values, 30))
    high_threshold = float(np.percentile(values, 70))

    phases = []

    for item in motion_values:

        motion = item["motion"]

        if motion >= high_threshold:
            phase = "HIGH_MOTION"

        elif motion <= low_threshold:
            phase = "STABLE"

        else:
            phase = "SETTLING"

        phases.append({
            "frame": item["frame"],
            "motion": round(motion, 5),
            "phase": phase
        })

    summary = {
        "video": str(VIDEO_FILE),
        "total_frames_analyzed": len(phases),
        "thresholds": {
            "low": low_threshold,
            "high": high_threshold
        },
        "phase_counts": {
            "HIGH_MOTION": sum(
                p["phase"] == "HIGH_MOTION" for p in phases
            ),
            "SETTLING": sum(
                p["phase"] == "SETTLING" for p in phases
            ),
            "STABLE": sum(
                p["phase"] == "STABLE" for p in phases
            )
        },
        "frames": phases
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w") as file:
        json.dump(summary, file, indent=4)

    print("\nMOTION PHASE ANALYSIS")
    print("---------------------")
    print("Frames analyzed:", len(phases))

    for phase, count in summary["phase_counts"].items():
        print(f"{phase}: {count}")

    print("\nResults saved:", OUTPUT_FILE)


if __name__ == "__main__":
    analyze_motion_phases()
