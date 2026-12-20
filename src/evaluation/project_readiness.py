
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]

EXPERIMENT_FILE = ROOT / "results" / "experiments.csv"
DATASET_FILE = ROOT / "data" / "processed" / "training_dataset.csv"
MODEL_FILE = ROOT / "models" / "dice_classifier.joblib"


def check_readiness():

    print("\nAI DICE PROJECT READINESS")
    print("=========================")

    if not EXPERIMENT_FILE.is_file():
        print("Experiment log: MISSING")
        return

    with open(
        EXPERIMENT_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        experiments = list(csv.DictReader(file))

    eligible = []

    for record in experiments:

        if (
            record.get("video_type") == "genuine"
            and record.get("verification_status") == "verified"
            and record.get("actual_result") in ["1", "2", "3", "4", "5", "6"]
        ):

            eligible.append(record)

    print("Total experiment records:", len(experiments))
    print("Verified genuine candidates:", len(eligible))

    distribution = Counter(
        record["actual_result"] for record in eligible
    )

    print("\nVerified candidate face distribution:")

    for face in range(1, 7):
        print(f"Face {face}: {distribution[str(face)]}")

    print("\nFILES")

    print("Training dataset:", "FOUND" if DATASET_FILE.is_file() else "MISSING")
    print("Model file:", "FOUND" if MODEL_FILE.is_file() else "MISSING")

    if not eligible:
        print("\nREADINESS: NOT READY")
        print("No verified genuine experiments available.")

    elif len(distribution) < 6:
        print("\nREADINESS: NOT READY")
        print("All six faces need to be represented.")

    else:
        print("\nREADINESS: CANDIDATE DATA AVAILABLE")
        print("This does not establish statistical sufficiency or predictability.")


if __name__ == "__main__":
    check_readiness()
