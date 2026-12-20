
import json
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

QUALITY_FILE = ROOT / "results" / "video_quality_report.json"
BATCH_FILE = ROOT / "results" / "batch_summary.json"
CLASSIFICATION_FILE = ROOT / "results" / "video_dataset_classification.json"
EXPERIMENT_FILE = ROOT / "results" / "experiments.csv"

OUTPUT_FILE = ROOT / "results" / "master_report.json"


def load_json(path):

    if not path.is_file():
        return None

    try:
        with open(path, "r") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return None


def count_experiments():

    if not EXPERIMENT_FILE.is_file():
        return 0

    with open(
        EXPERIMENT_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        return sum(1 for row in csv.DictReader(file))


def build_master_report():

    quality = load_json(QUALITY_FILE)
    batch = load_json(BATCH_FILE)
    classification = load_json(CLASSIFICATION_FILE)

    report = {
        "project": "AI Dice Prediction System",
        "video_quality": quality,
        "batch_analysis": batch,
        "dataset_classification": classification,
        "experiment_log_entries": count_experiments(),
        "real_experiments_available": False,
        "prediction_model_status": "NOT TRAINED",
        "overall_status": "SOFTWARE TESTING PHASE",
        "scientific_warning": (
            "The current video is synthetic. No genuine dice "
            "experiments have been collected. The system has "
            "not demonstrated dice outcome prediction ability."
        )
    }

    if classification:
        report["real_experiments_available"] = (
            classification["real_candidate_count"] > 0
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w") as file:
        json.dump(report, file, indent=4)

    print("\nMASTER PROJECT REPORT")
    print("---------------------")
    print("Experiment log entries:", report["experiment_log_entries"])
    print("Prediction model:", report["prediction_model_status"])
    print("Overall status:", report["overall_status"])
    print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    build_master_report()
