
import json
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "results" / "complete_motion_report.json"
OUTPUT_FILE = ROOT / "results" / "motion_dashboard.png"


def create_dashboard():

    if not INPUT_FILE.is_file():
        print("Complete motion report not found.")
        return

    with open(INPUT_FILE, "r") as file:
        report = json.load(file)

    analysis = report["analysis"]

    features = analysis["motion_features"]
    phases = analysis["motion_phases"]["phase_counts"]
    final_frames = analysis["final_frames"]
    trends = analysis["motion_trends"]
    strength = analysis["trend_strength"]
    stability = analysis["stability"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Motion phase distribution
    axes[0, 0].bar(
        phases.keys(),
        phases.values()
    )
    axes[0, 0].set_title("Motion Phase Distribution")
    axes[0, 0].set_ylabel("Frame Count")
    axes[0, 0].tick_params(axis="x", rotation=15)

    # Final frame motion
    final_values = [
        final_frames["minimum_motion"],
        final_frames["average_motion"],
        final_frames["maximum_motion"]
    ]

    axes[0, 1].bar(
        ["Minimum", "Average", "Maximum"],
        final_values
    )
    axes[0, 1].set_title("Final 30 Frame Motion")
    axes[0, 1].set_ylabel("Motion Value")

    # Motion transition counts
    trend_values = [
        trends["increasing_transitions"],
        trends["decreasing_transitions"],
        trends["unchanged_transitions"]
    ]

    axes[1, 0].bar(
        ["Increasing", "Decreasing", "Unchanged"],
        trend_values
    )
    axes[1, 0].set_title("Motion Transition Counts")
    axes[1, 0].tick_params(axis="x", rotation=15)

    # Summary
    axes[1, 1].axis("off")

    summary = (
        f"Frames analyzed: {features['frames_analyzed']}\n\n"
        f"Stable final window: "
        f"{stability['final_stable_window']}\n\n"
        f"Final stable frames: "
        f"{final_frames['stable_frame_count']}\n\n"
        f"Trend strength: {strength['trend_strength']}\n\n"
        f"Motion variability: "
        f"{features['motion_variability']:.5f}"
    )

    axes[1, 1].text(
        0.05,
        0.95,
        summary,
        va="top",
        fontsize=12
    )

    fig.suptitle(
        "AI Dice Prediction - Motion Analysis Dashboard",
        fontsize=15
    )

    plt.tight_layout()

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.savefig(OUTPUT_FILE)

    print("Dashboard saved:", OUTPUT_FILE)

    plt.show()


if __name__ == "__main__":
    create_dashboard()
