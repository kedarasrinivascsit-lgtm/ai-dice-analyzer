
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]

CSV_FILE = ROOT / "results" / "experiments.csv"


def generate_statistics():

    print("\nEXPERIMENT STATISTICS")
    print("=====================")

    if not CSV_FILE.is_file():
        print("Experiment file not found.")
        return

    with open(
        CSV_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        records = list(csv.DictReader(file))

    video_types = Counter()
    verification = Counter()
    face_counts = Counter()

    missing_videos = 0

    for record in records:

        video_types[record.get("video_type", "unknown")] += 1

        verification[
            record.get("verification_status", "unverified")
        ] += 1

        result = record.get("actual_result", "")

        if result in ["1", "2", "3", "4", "5", "6"]:
            face_counts[result] += 1

        video_path = record.get("video_path", "").strip()

        if video_path:

            path = Path(video_path)

            if not path.is_absolute():
                path = ROOT / path

            if not path.is_file():
                missing_videos += 1

        else:
            missing_videos += 1

    print("Total experiments:", len(records))

    print("\nVIDEO TYPES")

    for video_type in ["genuine", "synthetic", "unknown"]:
        print(video_type, ":", video_types[video_type])

    print("\nVERIFICATION")

    for status in ["verified", "unverified"]:
        print(status, ":", verification[status])

    print("\nDICE FACE DISTRIBUTION")

    for face in range(1, 7):
        print(
            f"Face {face}: {face_counts[str(face)]}"
        )

    print("\nMissing video files:", missing_videos)


if __name__ == "__main__":
    generate_statistics()
