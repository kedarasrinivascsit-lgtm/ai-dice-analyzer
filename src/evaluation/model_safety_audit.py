from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MODEL_FILE = ROOT / "models" / "dice_classifier.joblib"
DATASET_FILE = ROOT / "data" / "processed" / "training_dataset.csv"


def audit():

    print("\nMODEL SAFETY AUDIT")
    print("==================")

    if DATASET_FILE.exists():
        print("Training dataset: FOUND")
    else:
        print("Training dataset: MISSING")

    if MODEL_FILE.exists():
        print("Model file: FOUND")
        print("WARNING: Existing model file must be independently verified.")
    else:
        print("Model file: NOT FOUND")

    print("\nSAFETY STATUS")

    if not MODEL_FILE.exists():
        print("No trained model is currently available.")
    else:
        print("An existing model file is present; do not assume it is valid.")

    print("\nAudit completed.")


if __name__ == "__main__":
    audit()