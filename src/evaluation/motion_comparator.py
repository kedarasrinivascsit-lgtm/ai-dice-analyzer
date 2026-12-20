
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

EXPERIMENT_FILE = ROOT / "results" / "experiments.csv"
OUTPUT_FILE = ROOT / "results" / "motion_comparison.json"


def compare_experiments():

    if not EXPERIMENT_FILE.is_file():
        print("Experiment log not found.")
        return

    comparisons = []

    with open(
        EXPERIMENT_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            video_path = row.get("video_path", "").strip()

            if not video_path:
                continue

            motion_file = ROOT / "results" / "motion_features.json"

            if not motion_file.is_file():
                print("Motion features not found.")
                return

            with open(motion_file, "r") as motion_data:
                features = json.load(motion_data)

            comparisons.append({
                "trial_id": row.get("trial_id", ""),
                "video_path": video_path,
                "average_motion": features.get(
                    "average_motion"
                ),
                "maximum_motion": features.get(
                    "maximum_motion"
                ),
                "motion_variability": features.get(
                    "motion_variability"
                ),
                "actual_result": row.get("actual_result", "")
            })

    report = {
        "experiment_count": len(comparisons),
        "comparisons": comparisons,
        "warning": (
            "Only one current motion feature file is available. "
            "Do not treat these entries as independent video "
            "measurements until each trial has its own features."
        )
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w") as file:
        json.dump(report, file, indent=4)

    print("\nMOTION COMPARISON")
    print("-----------------")
    print("Experiment entries:", len(comparisons))
    print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    compare_experiments()
