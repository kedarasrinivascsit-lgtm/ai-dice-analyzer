
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.video.motion_analyzer import MotionAnalyzer


class DatasetBuilder:

    def __init__(self):

        self.experiment_file = ROOT / "results" / "experiments.csv"

        self.output_file = (
            ROOT / "data" / "processed" / "training_dataset.csv"
        )

        self.analyzer = MotionAnalyzer()

        self.feature_columns = [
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

    def load_experiments(self):

        if not self.experiment_file.is_file():
            raise FileNotFoundError("Experiment database not found.")

        with open(
            self.experiment_file,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            return list(csv.DictReader(file))

    def build(self):

        experiments = self.load_experiments()

        dataset = []
        skipped = 0

        print("\nVERIFIED DATASET BUILDER")
        print("=======================")

        for index, experiment in enumerate(experiments, start=1):

            try:

                if experiment.get("video_type") != "genuine":
                    raise ValueError("Video is not marked genuine.")

                if experiment.get("verification_status") != "verified":
                    raise ValueError("Experiment is not verified.")

                actual_result = int(experiment["actual_result"])

                if actual_result not in range(1, 7):
                    raise ValueError("Invalid dice result.")

                video_value = experiment.get("video_path", "").strip()

                if not video_value:
                    raise ValueError("Missing video path.")

                video_path = Path(video_value)

                if not video_path.is_absolute():
                    video_path = ROOT / video_path

                if not video_path.is_file():
                    raise ValueError("Video file does not exist.")

                if video_path.suffix.lower() not in [
                    ".mp4", ".avi", ".mov", ".mkv"
                ]:
                    raise ValueError("Unsupported video format.")

                filename = video_path.name.lower()

                if "synthetic" in filename or "test" in filename:
                    raise ValueError("Synthetic/test video excluded.")

                print(f"\nProcessing experiment {index}...")

                features = self.analyzer.analyze_video(
                    str(video_path)
                )

                if not features:
                    raise ValueError("Feature extraction failed.")

                row = {
                    "trial_id": experiment["trial_id"],
                    "actual_result": actual_result,
                    "video_path": str(video_path)
                }

                for column in self.feature_columns:

                    if column not in features:
                        raise ValueError(f"Missing feature: {column}")

                    row[column] = features[column]

                dataset.append(row)

                print("Verified candidate processed.")

            except (
                ValueError,
                KeyError,
                TypeError,
                OSError
            ) as error:

                print("Excluded experiment:", error)
                skipped += 1

        columns = [
            "trial_id",
            "actual_result",
            "video_path"
        ] + self.feature_columns

        self.output_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            self.output_file,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=columns
            )

            writer.writeheader()
            writer.writerows(dataset)

        print("\nDATASET SUMMARY")
        print("----------------")
        print("Verified candidate records:", len(dataset))
        print("Excluded records:", skipped)
        print("Saved:", self.output_file)
        print("Manual verification is still essential.")


if __name__ == "__main__":

    builder = DatasetBuilder()
    builder.build()
