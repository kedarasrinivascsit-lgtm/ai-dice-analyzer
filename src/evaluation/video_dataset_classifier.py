
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_FOLDER = ROOT / "data" / "processed" / "motion_features"
OUTPUT_FILE = ROOT / "results" / "video_dataset_classification.json"


def classify_videos():

    if not INPUT_FOLDER.is_dir():
        print("Motion features folder not found.")
        return

    files = list(INPUT_FOLDER.glob("*_motion.json"))

    synthetic_videos = []
    real_candidate_videos = []

    for file_path in files:

        try:
            with open(file_path, "r") as file:
                data = json.load(file)

            video_name = data.get("video", file_path.stem).lower()

            if "synthetic" in video_name or "test" in video_name:
                synthetic_videos.append(data["video"])
            else:
                real_candidate_videos.append(data["video"])

        except (OSError, json.JSONDecodeError, KeyError):
            print("Skipping invalid file:", file_path.name)

    report = {
        "synthetic_videos": synthetic_videos,
        "real_candidate_videos": real_candidate_videos,
        "synthetic_count": len(synthetic_videos),
        "real_candidate_count": len(real_candidate_videos),
        "warning": (
            "Filename classification is only a preliminary filter. "
            "A real candidate is not verified real experimental data. "
            "Manually verify every video before model training."
        )
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w") as file:
        json.dump(report, file, indent=4)

    print("\nVIDEO DATASET CLASSIFICATION")
    print("----------------------------")
    print("Synthetic videos:", len(synthetic_videos))
    print("Real candidates:", len(real_candidate_videos))
    print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    classify_videos()
