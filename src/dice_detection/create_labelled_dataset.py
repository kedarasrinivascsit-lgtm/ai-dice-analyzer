
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

OUTPUT = ROOT / "data" / "processed" / "labelled_dice_dataset.csv"

random.seed(42)

rows = []

for board_id in range(1, 101):
    dice_numbers = [
        random.randint(1, 6)
        for _ in range(10)
    ]

    for die_index, face in enumerate(dice_numbers, start=1):
        rows.append({
            "board_id": board_id,
            "die_id": die_index,
            "expected_face": face,
            "image_type": "synthetic"
        })

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=[
            "board_id",
            "die_id",
            "expected_face",
            "image_type"
        ]
    )

    writer.writeheader()
    writer.writerows(rows)

print("LABELLED DATASET CREATED")
print("=========================")
print("Boards:", 100)
print("Dice records:", len(rows))
print("Output:", OUTPUT)
