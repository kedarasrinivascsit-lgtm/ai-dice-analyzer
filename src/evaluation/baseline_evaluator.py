
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV_FILE = ROOT / "results" / "experiments.csv"


def evaluate():

    if not CSV_FILE.exists():
        print("Experiment file not found.")
        return

    with open(CSV_FILE, "r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    actual_results = []

    for row in rows:
        try:
            face = int(row["actual_result"])

            if 1 <= face <= 6:
                actual_results.append(face)

        except (ValueError, KeyError):
            continue

    if not actual_results:
        print("No genuine experiments available.")
        print("Collect real dice results before evaluation.")
        return

    correct = 0

    random.seed(42)

    for actual in actual_results:
        prediction = random.randint(1, 6)

        if prediction == actual:
            correct += 1

    accuracy = correct / len(actual_results) * 100

    print("\n====== RANDOM BASELINE ======")
    print("Experiments:", len(actual_results))
    print("Correct predictions:", correct)
    print(f"Random baseline accuracy: {accuracy:.2f}%")
    print("Theoretical fair-die baseline: 16.67%")
    print("=============================")


if __name__ == "__main__":
    evaluate()
