
import csv
import json
import math
import joblib

from collections import Counter
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)


class DiceModelTrainer:

    def __init__(self):

        self.root = Path(__file__).resolve().parents[2]

        self.dataset_file = (
            self.root / "data" / "processed" /
            "training_dataset.csv"
        )

        self.experiment_file = (
            self.root / "results" / "experiments.csv"
        )

        self.model_folder = self.root / "models"

        self.model_file = (
            self.model_folder / "dice_classifier.joblib"
        )

        self.report_file = (
            self.root / "results" / "model_report.json"
        )

        self.features = [
            "frames_analyzed",
            "average_motion",
            "maximum_motion",
            "motion_variability",
            "average_horizontal_motion",
            "average_vertical_motion",
            "average_frame_change",
            "high_motion_frames",
            "low_motion_frames"
        ]

    def load_dataset(self):

        if not self.dataset_file.is_file():
            raise FileNotFoundError(
                "Training dataset not found. "
                "Run dataset_builder.py first."
            )

        with open(
            self.dataset_file,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            return list(csv.DictReader(file))

    def verify_experiment_log(self):

        if not self.experiment_file.is_file():
            return False

        with open(
            self.experiment_file,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            experiments = list(csv.DictReader(file))

        valid_ids = set()

        for experiment in experiments:

            trial_id = experiment.get("trial_id", "").strip()
            video_path = experiment.get("video_path", "").strip()
            actual_result = experiment.get("actual_result", "").strip()

            if not trial_id or not video_path:
                continue

            if actual_result not in ["1", "2", "3", "4", "5", "6"]:
                continue

            path = Path(video_path)

            if not path.is_absolute():
                path = self.root / path

            if not path.is_file():
                continue

            filename = path.name.lower()

            if "synthetic" in filename or "test" in filename:
                continue

            valid_ids.add(trial_id)

        return valid_ids

    def train(self):

        print("\nAI DICE MODEL TRAINER")
        print("====================")

        records = self.load_dataset()

        if not records:
            print("Training blocked: dataset is empty.")
            return

        verified_ids = self.verify_experiment_log()

        if not verified_ids:
            print(
                "Training blocked: no verified experiment "
                "candidates found in the experiment log."
            )
            print("Collect and manually verify genuine dice experiments first.")
            return

        X = []
        y = []

        for record in records:

            try:

                trial_id = record["trial_id"]

                if trial_id not in verified_ids:
                    continue

                values = [
                    float(record[column])
                    for column in self.features
                ]

                target = int(record["actual_result"])

                if target not in range(1, 7):
                    continue

                if not all(math.isfinite(v) for v in values):
                    continue

                X.append(values)
                y.append(target)

            except (ValueError, KeyError, TypeError):
                continue

        if not X:
            print("Training blocked: no valid verified records.")
            return

        counts = Counter(y)

        print("\nDATASET INFORMATION")
        print("-------------------")
        print("Valid records:", len(y))
        print("Class distribution:", dict(counts))

        if len(counts) != 6:
            print("Training stopped: all six faces must be represented.")
            return

        if min(counts.values()) < 5:
            print(
                "Training stopped: at least 5 records per face "
                "are required by this prototype."
            )
            return

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=2,
            random_state=42,
            class_weight="balanced"
        )

        print("\nTraining model...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        balanced_accuracy = balanced_accuracy_score(
            y_test,
            predictions
        )

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=[1, 2, 3, 4, 5, 6]
        )

        report = {
            "training_samples": len(X_train),
            "testing_samples": len(X_test),
            "accuracy_percentage": round(accuracy * 100, 2),
            "balanced_accuracy_percentage": round(
                balanced_accuracy * 100, 2
            ),
            "uniform_random_baseline_percentage": 16.67,
            "class_distribution": dict(counts),
            "confusion_matrix": matrix.tolist(),
            "classification_report": classification_report(
                y_test,
                predictions,
                labels=[1, 2, 3, 4, 5, 6],
                output_dict=True,
                zero_division=0
            ),
            "validation": (
                "Random stratified holdout. Not independently "
                "validated on future experiments."
            ),
            "scientific_status": "EXPLORATORY ONLY"
        }

        self.model_folder.mkdir(parents=True, exist_ok=True)
        self.report_file.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            {
                "model": model,
                "features": self.features
            },
            self.model_file
        )

        with open(
            self.report_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(report, file, indent=4)

        print("\nMODEL EVALUATION")
        print("----------------")
        print("Training samples:", len(X_train))
        print("Testing samples:", len(X_test))
        print("Accuracy:", report["accuracy_percentage"], "%")
        print("Balanced accuracy:", report[
            "balanced_accuracy_percentage"
        ], "%")
        print("\nModel saved:", self.model_file)
        print("Report saved:", self.report_file)
        print("\nTraining completed. Results remain exploratory.")

    def predict(self, feature_values):

        if not self.model_file.is_file():
            raise FileNotFoundError("Train the model first.")

        saved = joblib.load(self.model_file)

        model = saved["model"]
        features = saved["features"]

        values = [
            float(feature_values[column])
            for column in features
        ]

        if not all(math.isfinite(value) for value in values):
            raise ValueError("Features must contain finite numbers.")

        probabilities = model.predict_proba([values])[0]

        return {
            int(face): round(float(probability), 4)
            for face, probability in zip(
                model.classes_,
                probabilities
            )
        }


if __name__ == "__main__":

    trainer = DiceModelTrainer()
    trainer.train()
