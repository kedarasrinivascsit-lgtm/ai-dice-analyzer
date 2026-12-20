
import json
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "results" / "motion_phases.json"
OUTPUT_FILE = ROOT / "results" / "phase_timeline.png"


def visualize_phases():

    if not INPUT_FILE.is_file():
        print("Motion phase data not found.")
        return

    with open(INPUT_FILE, "r") as file:
        data = json.load(file)

    frames = data["frames"]

    frame_numbers = [item["frame"] for item in frames]
    motion_values = [item["motion"] for item in frames]

    phase_values = {
        "HIGH_MOTION": 3,
        "SETTLING": 2,
        "STABLE": 1
    }

    phases = [
        phase_values[item["phase"]]
        for item in frames
    ]

    plt.figure(figsize=(12, 6))

    plt.subplot(2, 1, 1)
    plt.plot(frame_numbers, motion_values)
    plt.ylabel("Motion")
    plt.title("Motion Intensity Over Time")
    plt.grid(alpha=0.3)

    plt.subplot(2, 1, 2)
    plt.step(frame_numbers, phases, where="post")
    plt.yticks(
        [1, 2, 3],
        ["Stable", "Settling", "High Motion"]
    )
    plt.xlabel("Frame Number")
    plt.ylabel("Detected Phase")
    plt.title("Motion Phase Timeline")
    plt.grid(alpha=0.3)

    plt.tight_layout()

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.savefig(OUTPUT_FILE)

    print("Phase timeline saved:", OUTPUT_FILE)

    plt.show()


if __name__ == "__main__":
    visualize_phases()
