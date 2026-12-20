
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.video.motion_analyzer import MotionAnalyzer
from src.video.video_validator import VideoValidator
from src.prediction.model_trainer import DiceModelTrainer


class DicePredictor:

    def __init__(self):

        self.analyzer = MotionAnalyzer()
        self.validator = VideoValidator()
        self.trainer = DiceModelTrainer()

        self.output_file = (
            ROOT / "results" / "latest_prediction.json"
        )

    def is_synthetic(self, video_path):

        filename = video_path.name.lower()

        return (
            "synthetic" in filename
            or "test" in filename
        )

    def predict_video(self, video_path):

        video_path = Path(video_path)

        if not video_path.is_absolute():
            video_path = ROOT / video_path

        if not video_path.is_file():
            raise FileNotFoundError(
                f"Video not found: {video_path}"
            )

        if self.is_synthetic(video_path):
            print("\nPREDICTION BLOCKED")
            print("Synthetic/test videos cannot be used for real predictions.")
            return None

        print("\nVALIDATING VIDEO...")

        if not self.validator.validate(video_path):
            print("\nPrediction cancelled: Invalid video.")
            return None

        if not self.trainer.model_file.is_file():

            print("\nMODEL NOT TRAINED")
            print("No trained model is available.")
            print("Prediction cannot proceed.")
            return None

        print("\nANALYZING VIDEO...")

        features = self.analyzer.analyze_video(
            str(video_path)
        )

        if not features:
            print("Prediction cancelled: Feature extraction failed.")
            return None

        probabilities = self.trainer.predict(features)

        if not probabilities:
            print("Prediction cancelled: No probabilities returned.")
            return None

        candidate = max(
            probabilities,
            key=probabilities.get
        )

        confidence = float(probabilities[candidate])

        report = {
            "video": str(video_path),
            "candidate_face": candidate,
            "probabilities": probabilities,
            "confidence": confidence,
            "confidence_percentage": round(
                confidence * 100, 2
            ),
            "prediction_status": "EXPLORATORY",
            "validated": False,
            "scientific_warning": (
                "A candidate prediction is not evidence of "
                "reliable dice outcome prediction. Model "
                "performance must be tested on independent "
                "genuine experiments."
            )
        }

        self.output_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            self.output_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(report, file, indent=4)

        print("\nAI DICE PREDICTION")
        print("==================")

        for face in range(1, 7):
            probability = probabilities.get(face, 0)

            print(
                f"Face {face}: {probability * 100:.2f}%"
            )

        print("\nCandidate face:", candidate)
        print("Prediction status: EXPLORATORY")
        print("Validated: No")

        print("\nReport saved:", self.output_file)

        return report


if __name__ == "__main__":

    if len(sys.argv) < 2:

        print("Usage:")
        print(
            'python src/prediction/predictor.py '
            '"data/raw/experiment.mp4"'
        )

    else:

        predictor = DicePredictor()

        try:
            predictor.predict_video(sys.argv[1])

        except Exception as error:
            print("\nPrediction error:", error)
