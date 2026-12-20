
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATASET_FILE = (
    ROOT / "data" / "processed" / "training_dataset.csv"
)


def check_dataset():

    print("\nTRAINING DATASET CHECKER")
    print("=======================")

    if not DATASET_FILE.is_file():
        print("Training dataset not found.")
        return

    with open(
        DATASET_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)
        rows = list(reader)

    print("Total training records:", len(rows))

    if not rows:
        print("STATUS: EMPTY DATASET")
        print("Model training must remain disabled.")
        return

    labels = {}

    for row in rows:
        label = row["actual_result"]
        labels[label] = labels.get(label, 0) + 1

    print("\nDice result distribution:")

    for face in range(1, 7):
        print(
            f"Face {face}: {labels.get(str(face), 0)}"
        )

    print("\nSTATUS: DATASET CONTAINS RECORDS")
    print("Manual source verification is still required.")


if __name__ == "__main__":
    check_dataset()
