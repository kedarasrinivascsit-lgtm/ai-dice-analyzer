import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

EXPERIMENT_FILE = ROOT / "results" / "experiments.csv"
OUTPUT_FILE = ROOT / "results" / "dataset_integrity_report.txt"


def check_dataset():

    print("\nDATASET INTEGRITY CHECK")
    print("=======================")

    if not EXPERIMENT_FILE.exists():
        print("Experiment file not found.")
        return

    total = 0
    valid = 0
    missing_video = 0
    invalid_label = 0
    synthetic_video = 0

    with open(
        EXPERIMENT_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            total += 1

            video_path = Path(row["video_path"])
            actual_result = row["actual_result"]

            if not video_path.is_absolute():
                video_path = ROOT / video_path

            if not video_path.is_file():
                missing_video += 1
                continue

            if actual_result not in ["1", "2", "3", "4", "5", "6"]:
                invalid_label += 1
                continue

            filename = video_path.name.lower()

            if "synthetic" in filename or "test" in filename:
                synthetic_video += 1
                continue

            valid += 1

    report = [
        "DATASET INTEGRITY REPORT",
        "========================",
        f"Total experiment entries: {total}",
        f"Valid candidate entries: {valid}",
        f"Missing videos: {missing_video}",
        f"Invalid labels: {invalid_label}",
        f"Synthetic/test videos excluded: {synthetic_video}",
        "",
        "Note: Valid candidate entries are not automatically",
        "verified genuine experiments. Manual verification is required."
    ]

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_FILE.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n".join(report))
    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    check_dataset()