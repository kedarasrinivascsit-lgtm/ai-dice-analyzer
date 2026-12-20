
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data" / "processed" / "training_dataset.csv"

if not DATASET.exists():
    print("Training dataset has not been built yet.")
    raise SystemExit

with open(DATASET, "r", newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

valid = []

for row in rows:
    try:
        face = int(row["actual_result"])
        if 1 <= face <= 6:
            valid.append(row)
    except (ValueError, KeyError):
        continue

counts = Counter(int(row["actual_result"]) for row in valid)

print("\n====== TRAINING DATA VALIDATION ======")
print("Total rows:", len(rows))
print("Valid labeled rows:", len(valid))

for face in range(1, 7):
    print(f"Face {face}: {counts[face]} samples")

missing = [face for face in range(1, 7) if counts[face] == 0]

if missing:
    print("\nMissing face labels:", missing)
    print("Collect genuine experiments for these faces.")
elif len(valid) < 300:
    print("\nDataset is still small.")
    print("Collect more genuine experiments before evaluating accuracy.")
else:
    print("\nAll six faces are represented.")
    print("This is a preliminary dataset check, not proof of prediction accuracy.")

print("======================================")
