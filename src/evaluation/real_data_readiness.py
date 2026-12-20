
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

EXPERIMENT_FILE = ROOT / "results" / "experiments.csv"
MINIMUM_PER_FACE = 5


def check_readiness():

    if not EXPERIMENT_FILE.is_file():
        print("Experiment log not found.")
        return

    face_counts = Counter()
    valid_experiments = 0
    missing_videos = 0
    invalid_labels = 0

    with open(
        EXPERIMENT_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            video_path = row.get("video_path", "").strip()
            result = row.get("actual_result", "").strip()

            if not video_path:
                continue

            path = Path(video_path)

            if not path.is_absolute():
                path = ROOT / path

            if not path.is_file():
                missing_videos += 1
                continue

            if result not in ["1", "2", "3", "4", "5", "6"]:
                invalid_labels += 1
                continue

            face_counts[result] += 1
            valid_experiments += 1

    print("\nREAL DATA READINESS")
    print("-------------------")

    print("Valid experiments:", valid_experiments)
    print("Missing videos:", missing_videos)
    print("Invalid labels:", invalid_labels)

    for face in range(1, 7):
        count = face_counts[str(face)]
        print(f"Face {face}: {count} experiments")

    ready = all(
        face_counts[str(face)] >= MINIMUM_PER_FACE
        for face in range(1, 7)
    )

    if ready:
        print("\nMinimum collection threshold reached.")
    else:
        print("\nNOT READY: More genuine experiments required.")

    print(
        "\nNote: Five samples per face is only a software "
        "minimum, not enough to establish reliable prediction accuracy."
    )


if __name__ == "__main__":
    check_readiness()
