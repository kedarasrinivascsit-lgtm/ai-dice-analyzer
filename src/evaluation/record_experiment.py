
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluation.experiment_logger import ExperimentLogger

logger = ExperimentLogger()

SUPPORTED_FORMATS = {".mp4", ".avi", ".mov", ".mkv"}

print("\n=== DICE EXPERIMENT RECORDER ===")

# 1. Get and validate video path
video_path = input("Enter video file path: ").strip().strip('"')

if not video_path:
    print("Error: Video path cannot be empty.")
    sys.exit()

path = Path(video_path)

if not path.is_absolute():
    path = ROOT / path

path = path.resolve()

if not path.is_file():
    print("Error: Video file does not exist.")
    sys.exit()

if path.suffix.lower() not in SUPPORTED_FORMATS:
    print("Error: Unsupported video format.")
    print("Supported formats:", ", ".join(sorted(SUPPORTED_FORMATS)))
    sys.exit()

# 2. Validate actual dice result
actual_result = input("Enter actual dice result (1-6): ").strip()

if actual_result not in {"1", "2", "3", "4", "5", "6"}:
    print("Error: Dice result must be a number from 1 to 6.")
    sys.exit()

# 3. Validate video provenance
video_type = input(
    "Video type (genuine/synthetic/unknown): "
).strip().lower()

if video_type not in {"genuine", "synthetic", "unknown"}:
    print("Error: Invalid video type.")
    sys.exit()

# 4. Validate verification status
verification_status = input(
    "Verification (verified/unverified): "
).strip().lower()

if verification_status not in {"verified", "unverified"}:
    print("Error: Invalid verification status.")
    sys.exit()

if verification_status == "verified" and video_type != "genuine":
    print("Error: Only genuine videos can be marked verified.")
    sys.exit()

if verification_status == "verified":
    print("\nIMPORTANT:")
    print("Confirm that this is an authentic physical dice experiment.")
    print("The video must show the real experiment and its actual result.")
    print("This software cannot independently verify video authenticity.")

    confirmation = input("Have you manually checked it? (yes/no): ").strip().lower()

    if confirmation != "yes":
        print("Recording cancelled. Use unverified status instead.")
        sys.exit()

# 5. Optional information
session_id = input("Enter session ID (optional): ").strip()
notes = input("Enter notes (optional): ").strip()

# 6. Save experiment
try:
    logger.add_experiment(
        video_path=str(path),
        actual_result=int(actual_result),
        notes=notes,
        video_type=video_type,
        verification_status=verification_status,
        session_id=session_id
    )

    print("\nExperiment recorded successfully.")
    print("Actual result:", actual_result)
    print("Video type:", video_type)
    print("Verification:", verification_status)

except (ValueError, TypeError) as error:
    print("Error:", error)
