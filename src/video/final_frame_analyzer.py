
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "results" / "motion_phases.json"
OUTPUT_FILE = ROOT / "results" / "final_frame_report.json"


def analyze_final_frames():

    if not INPUT_FILE.is_file():
        print("Motion phase data not found.")
        return

    with open(INPUT_FILE, "r") as file:
        data = json.load(file)

    frames = data["frames"]

    if not frames:
        print("No frame data available.")
        return

    last_frames = frames[-30:]

    motions = [
        item["motion"] for item in last_frames
    ]

    average_motion = float(np.mean(motions))
    maximum_motion = float(np.max(motions))
    minimum_motion = float(np.min(motions))

    stable_count = sum(
        item["phase"] == "STABLE"
        for item in last_frames
    )

    report = {
        "frames_inspected": len(last_frames),
        "average_motion": average_motion,
        "maximum_motion": maximum_motion,
        "minimum_motion": minimum_motion,
        "stable_frame_count": stable_count,
        "stable_frame_percentage": (
            stable_count / len(last_frames) * 100
        ),
        "warning": (
            "Visible video motion cannot confirm the hidden "
            "dice orientation or whether the dice have stopped."
        )
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w") as file:
        json.dump(report, file, indent=4)

    print("\nFINAL FRAME ANALYSIS")
    print("--------------------")
    print(json.dumps(report, indent=4))
    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    analyze_final_frames()
