
import json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "results" / "motion_phases.json"
OUTPUT_FILE = ROOT / "results" / "motion_trend_report.json"


def analyze_trends():

    if not INPUT_FILE.is_file():
        print("Motion data not found.")
        return

    with open(INPUT_FILE, "r") as file:
        data = json.load(file)

    frames = data["frames"]

    if len(frames) < 2:
        print("Not enough frames.")
        return

    motions = np.array([
        item["motion"] for item in frames
    ])

    differences = np.diff(motions)

    increasing = int(np.sum(differences > 0))
    decreasing = int(np.sum(differences < 0))
    unchanged = int(np.sum(differences == 0))

    first_average = float(np.mean(motions[:len(motions)//2]))
    second_average = float(np.mean(motions[len(motions)//2:]))

    if second_average < first_average:
        overall_trend = "DECREASING"
    elif second_average > first_average:
        overall_trend = "INCREASING"
    else:
        overall_trend = "UNCHANGED"

    report = {
        "total_motion_transitions": len(differences),
        "increasing_transitions": increasing,
        "decreasing_transitions": decreasing,
        "unchanged_transitions": unchanged,
        "first_half_average_motion": first_average,
        "second_half_average_motion": second_average,
        "overall_trend": overall_trend,
        "warning": (
            "A visible motion trend does not reveal the hidden "
            "dice orientation or final face."
        )
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w") as file:
        json.dump(report, file, indent=4)

    print("\nMOTION TREND ANALYSIS")
    print("---------------------")
    print(json.dumps(report, indent=4))
    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    analyze_trends()
