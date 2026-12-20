
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "data" / "processed" / "labelled_dice_dataset.csv"
REPORT = ROOT / "results" / "synthetic_evaluation_report.csv"

with open(DATASET, "r", encoding="utf-8") as file:
    dataset = list(csv.DictReader(file))

with open(REPORT, "r", encoding="utf-8") as file:
    reports = list(csv.DictReader(file))

failed_boards = {
    int(row["board_id"])
    for row in reports
    if int(row["uncertain_faces"]) > 0
    or int(row["missed_dice"]) > 0
}

print("FAILED BOARD FACE LABELS")
print("=========================")

for board_id in sorted(failed_boards):
    print(f"\nBoard {board_id}:")

    for row in dataset:
        if int(row["board_id"]) == board_id:
            print(
                f"Die {row['die_id']}: "
                f"Expected face = {row['expected_face']}"
            )

print("\nTOTAL FAILED BOARDS:", len(failed_boards))

