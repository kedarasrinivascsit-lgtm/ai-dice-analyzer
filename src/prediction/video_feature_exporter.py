import json
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FEATURE_DIR = ROOT / "data" / "processed" / "motion_features"
OUTPUT_FILE = ROOT / "data" / "processed" / "video_features.csv"


def export_features():

    print("\nVIDEO FEATURE EXPORTER")
    print("======================")

    if not FEATURE_DIR.exists():
        print("Motion feature directory not found.")
        return

    files = list(FEATURE_DIR.glob("*_motion.json"))

    if not files:
        print("No individual motion feature files found.")
        return

    rows = []

    for file_path in files:

        try:
            with open(file_path, "r", encoding="utf-8") as file:
                features = json.load(file)

            rows.append({
                "video_name": file_path.name.replace("_motion.json", ""),
                "average_motion": features.get("average_motion", ""),
                "maximum_motion": features.get("maximum_motion", ""),
                "motion_variability": features.get("motion_variability", ""),
                "average_horizontal_motion": features.get(
                    "average_horizontal_motion", ""
                ),
                "average_vertical_motion": features.get(
                    "average_vertical_motion", ""
                ),
                "average_frame_change": features.get(
                    "average_frame_change", ""
                ),
                "frames_analyzed": features.get("frames_analyzed", ""),
                "label": ""
            })

        except (OSError, json.JSONDecodeError) as error:
            print("Skipped:", file_path.name, "-", error)

    if not rows:
        print("No valid feature records found.")
        return

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Videos exported:", len(rows))
    print("Labels left blank intentionally.")
    print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    export_features()