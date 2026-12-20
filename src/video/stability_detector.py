
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "results" / "motion_phases.json"
OUTPUT_FILE = ROOT / "results" / "stability_report.json"


def detect_stability():

    if not INPUT_FILE.is_file():
        print("Motion phase data not found.")
        return

    with open(INPUT_FILE, "r") as file:
        data = json.load(file)

    frames = data["frames"]

    if not frames:
        print("No frames available.")
        return

    stable_frames = [
        item for item in frames
        if item["phase"] == "STABLE"
    ]

    last_stable = None

    for item in reversed(frames):
        if item["phase"] == "STABLE":
            last_stable = item
        else:
            break

    if last_stable is None:
        report = {
            "stable_frames_total": len(stable_frames),
            "final_stable_window": False,
            "message": "No stable window at the end of the video."
        }
    else:
        first_frame = last_stable["frame"]

        final_window = []

        for item in reversed(frames):
            if item["phase"] != "STABLE":
                break
            final_window.append(item)

        final_window.reverse()

        report = {
            "stable_frames_total": len(stable_frames),
            "final_stable_window": True,
            "start_frame": final_window[0]["frame"],
            "end_frame": final_window[-1]["frame"],
            "duration_frames": len(final_window),
            "message": "A final low-motion window was detected.",
            "warning": (
                "Low visible motion does not prove that the "
                "hidden dice have stopped moving."
            )
        }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w") as file:
        json.dump(report, file, indent=4)

    print("\nSTABILITY DETECTION")
    print("-------------------")
    print(json.dumps(report, indent=4))
    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    detect_stability()
