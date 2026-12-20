
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
CSV_FILE = ROOT / "results" / "experiments.csv"

if not CSV_FILE.exists():
    print("No experiment dataset found.")
    raise SystemExit

with open(CSV_FILE, "r", newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

valid_rows = []

for row in rows:
    try:
        result = int(row["actual_result"])
        if 1 <= result <= 6:
            valid_rows.append(row)
    except (ValueError, KeyError):
        continue

print("\n=== DATASET SUMMARY ===")
print("Total experiments:", len(rows))
print("Valid experiments:", len(valid_rows))

counts = Counter(int(row["actual_result"]) for row in valid_rows)

print("\nActual dice result distribution:")

for face in range(1, 7):
    print(f"Face {face}: {counts[face]}")

print("\nVideos available:")

video_count = sum(
    1 for row in valid_rows
    if row.get("video_path") and Path(row["video_path"]).is_file()
)

print(video_count, "of", len(valid_rows))

if len(valid_rows) == 0:
    print("\nNo genuine experiments recorded yet.")
else:
    print("\nDataset check completed.")
