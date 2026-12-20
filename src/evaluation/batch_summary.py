
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_FOLDER = ROOT / "data" / "processed" / "motion_features"
OUTPUT_FILE = ROOT / "results" / "batch_summary.json"


def build_summary():

    if not INPUT_FOLDER.is_dir():
        print("Motion features folder not found.")
        return

    files = list(INPUT_FOLDER.glob("*_motion.json"))

    if not files:
        print("No motion feature files found.")
        return

    videos = []

    for file_path in files:

        try:
            with open(file_path, "r") as file:
                data = json.load(file)

            videos.append(data)

        except (OSError, json.JSONDecodeError):
            print("Skipping invalid file:", file_path.name)

    if not videos:
        print("No valid reports available.")
        return

    average_values = [
        video["average_motion"] for video in videos
    ]

    summary = {
        "total_videos": len(videos),
        "videos": videos,
        "overall_average_motion": sum(average_values) / len(average_values),
        "highest_motion_video": max(
            videos,
            key=lambda item: item["average_motion"]
        )["video"],
        "lowest_motion_video": min(
            videos,
            key=lambda item: item["average_motion"]
        )["video"],
        "warning": (
            "Synthetic and real videos must be identified "
            "separately. Motion statistics do not predict "
            "the final dice face."
        )
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w") as file:
        json.dump(summary, file, indent=4)

    print("\nBATCH SUMMARY")
    print("-------------")
    print("Total videos:", summary["total_videos"])
    print("Overall average motion:", summary["overall_average_motion"])
    print("Highest motion:", summary["highest_motion_video"])
    print("Lowest motion:", summary["lowest_motion_video"])
    print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    build_summary()
