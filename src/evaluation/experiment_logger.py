
import csv
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
CSV_FILE = RESULTS_DIR / "experiments.csv"

FIELDS = [
    "trial_id",
    "date",
    "video_path",
    "video_prediction",
    "physics_prediction",
    "actual_result",
    "video_correct",
    "physics_correct",
    "video_type",
    "verification_status",
    "session_id",
    "notes",
]


class ExperimentLogger:

    def __init__(self):

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        self.initialize_csv()

    def initialize_csv(self):

        if not CSV_FILE.exists():

            with open(
                CSV_FILE, "w", newline="", encoding="utf-8"
            ) as file:

                writer = csv.DictWriter(file, fieldnames=FIELDS)
                writer.writeheader()

            return

        with open(
            CSV_FILE, "r", newline="", encoding="utf-8"
        ) as file:

            old_rows = list(csv.DictReader(file))

        if not old_rows:
            return

        if list(old_rows[0].keys()) == FIELDS:
            return

        # Preserve existing records while adding new columns.
        with open(
            CSV_FILE, "w", newline="", encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()

            for old_row in old_rows:

                row = {
                    field: old_row.get(field, "")
                    for field in FIELDS
                }

                row["video_type"] = (
                    row["video_type"] or "unknown"
                )

                row["verification_status"] = (
                    row["verification_status"] or "unverified"
                )

                writer.writerow(row)

        print("Experiment CSV updated. Existing records preserved.")

    def add_experiment(
        self,
        video_path,
        actual_result,
        notes="",
        video_prediction="",
        physics_prediction="",
        video_type="unknown",
        verification_status="unverified",
        session_id=""
    ):

        actual_result = int(actual_result)

        if actual_result not in range(1, 7):
            raise ValueError("Actual result must be between 1 and 6.")

        for prediction in (video_prediction, physics_prediction):

            if prediction != "" and int(prediction) not in range(1, 7):
                raise ValueError("Predictions must be between 1 and 6.")

        if video_type not in ["genuine", "synthetic", "unknown"]:
            raise ValueError(
                "Video type must be genuine, synthetic, or unknown."
            )

        if verification_status not in ["verified", "unverified"]:
            raise ValueError(
                "Verification status must be verified or unverified."
            )

        with open(
            CSV_FILE, "r", newline="", encoding="utf-8"
        ) as file:

            rows = list(csv.DictReader(file))

        trial_id = max(
            (int(row["trial_id"]) for row in rows),
            default=0
        ) + 1

        row = {
            "trial_id": trial_id,
            "date": datetime.now().isoformat(timespec="seconds"),
            "video_path": video_path,
            "video_prediction": video_prediction,
            "physics_prediction": physics_prediction,
            "actual_result": actual_result,
            "video_correct": (
                int(video_prediction) == actual_result
                if video_prediction != "" else ""
            ),
            "physics_correct": (
                int(physics_prediction) == actual_result
                if physics_prediction != "" else ""
            ),
            "video_type": video_type,
            "verification_status": verification_status,
            "session_id": session_id,
            "notes": notes,
        }

        with open(
            CSV_FILE, "a", newline="", encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writerow(row)

        print(f"Experiment {trial_id} saved successfully.")
        print("Video type:", video_type)
        print("Verification:", verification_status)


if __name__ == "__main__":

    logger = ExperimentLogger()

    print("Experiment logger is ready.")
    print("CSV file:", CSV_FILE)
