
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.video.video_validator import VideoValidator
from src.video.video_metadata import analyze_metadata
from src.video.motion_analyzer import MotionAnalyzer


def run_pipeline():

    video_path = ROOT / "data" / "raw" / "synthetic_test.mp4"

    print("\n====== VIDEO PROCESSING PIPELINE ======")

    print("\nSTEP 1: VIDEO VALIDATION")

    validator = VideoValidator()

    if not validator.validate(video_path):
        print("Pipeline stopped: Invalid video.")
        return

    print("\nSTEP 2: METADATA EXTRACTION")

    metadata = analyze_metadata(video_path)

    if metadata is None:
        print("Pipeline stopped: Metadata extraction failed.")
        return

    print("\nSTEP 3: MOTION ANALYSIS")

    analyzer = MotionAnalyzer()

    features = analyzer.analyze_video(str(video_path))

    print("\nMOTION FEATURES")

    for name, value in features.items():
        print(f"{name}: {value}")

    print("\n====== PIPELINE COMPLETED ======")

    print("Synthetic video processed successfully.")
    print("No dice prediction or training was performed.")


if __name__ == "__main__":
    run_pipeline()
