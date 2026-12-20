
import csv
import json
import os


class AccuracyEvaluator:

    def __init__(self):

        self.data_file = "results/experiments.csv"
        self.output_file = "results/accuracy_report.json"

        self.faces = range(1, 7)

    def load_experiments(self):

        if not os.path.exists(self.data_file):
            raise FileNotFoundError(
                "Experiment database not found."
            )

        with open(
            self.data_file,
            "r",
            newline=""
        ) as file:

            return list(csv.DictReader(file))

    def create_confusion_matrix(self, trials, prediction_column):

        matrix = {
            str(actual): {
                str(predicted): 0
                for predicted in self.faces
            }
            for actual in self.faces
        }

        for trial in trials:

            actual = int(trial["actual_result"])
            predicted = int(trial[prediction_column])

            matrix[str(actual)][str(predicted)] += 1

        return matrix

    def evaluate_model(self, trials, prediction_column):

        total = len(trials)

        correct = sum(
            int(trial[prediction_column]) ==
            int(trial["actual_result"])
            for trial in trials
        )

        accuracy = correct / total if total else 0

        confusion = self.create_confusion_matrix(
            trials,
            prediction_column
        )

        per_face = {}

        for face in self.faces:

            actual_count = sum(
                int(trial["actual_result"]) == face
                for trial in trials
            )

            face_correct = confusion[str(face)][str(face)]

            per_face[str(face)] = {

                "actual_occurrences": actual_count,

                "correct_predictions": face_correct,

                "recall": (
                    round(face_correct / actual_count, 4)
                    if actual_count else None
                )
            }

        return {

            "total_trials": total,

            "correct_predictions": correct,

            "incorrect_predictions": total - correct,

            "accuracy_percentage": round(
                accuracy * 100, 2
            ),

            "random_uniform_baseline_percentage": 16.67,

            "confusion_matrix": confusion,

            "per_face_recall": per_face

        }

    def run(self):

        print("\nAI DICE ACCURACY EVALUATOR")
        print("==========================")

        trials = self.load_experiments()

        if not trials:

            print("\nNo real experiments available yet.")

            print(
                "Record actual experiments before "
                "measuring prediction accuracy."
            )

            return

        valid_trials = []

        invalid_trials = 0

        for trial in trials:

            try:

                actual = int(trial["actual_result"])

                video = int(trial["video_prediction"])

                physics = int(trial["physics_prediction"])

                if (
                    actual not in self.faces
                    or video not in self.faces
                    or physics not in self.faces
                ):
                    raise ValueError()

                valid_trials.append(trial)

            except (ValueError, TypeError, KeyError):

                invalid_trials += 1

        if not valid_trials:

            print("No valid experiments found.")
            return

        video_report = self.evaluate_model(
            valid_trials,
            "video_prediction"
        )

        physics_report = self.evaluate_model(
            valid_trials,
            "physics_prediction"
        )

        report = {

            "total_records": len(trials),

            "valid_trials": len(valid_trials),

            "invalid_trials": invalid_trials,

            "video_engine": video_report,

            "physics_engine": physics_report,

            "interpretation": (
                "Accuracy is measured only on recorded "
                "real experiment outcomes."
            )

        }

        os.makedirs("results", exist_ok=True)

        with open(
            self.output_file,
            "w"
        ) as file:

            json.dump(
                report,
                file,
                indent=4
            )

        print("\nVIDEO ENGINE")
        print("------------")

        print(
            "Accuracy:",
            video_report["accuracy_percentage"],
            "%"
        )

        print("\nPHYSICS ENGINE")
        print("--------------")

        print(
            "Accuracy:",
            physics_report["accuracy_percentage"],
            "%"
        )

        print("\nEXPERIMENT DETAILS")

        print("Valid trials:", len(valid_trials))

        print("Invalid trials:", invalid_trials)

        print("\nRandom uniform baseline: 16.67%")

        print("\nReport saved:", self.output_file)


if __name__ == "__main__":

    evaluator = AccuracyEvaluator()

    evaluator.run()
