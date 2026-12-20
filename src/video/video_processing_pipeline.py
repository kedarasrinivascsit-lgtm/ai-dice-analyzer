
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

STEPS = [
    (
        "Metadata Collection",
        ROOT / "src" / "video" / "batch_metadata_collector.py"
    ),
    (
        "Motion Analysis",
        ROOT / "src" / "video" / "batch_video_analyzer.py"
    ),
    (
        "Quality Checking",
        ROOT / "src" / "video" / "video_quality_checker.py"
    )
]


def run_pipeline():

    print("\nVIDEO PROCESSING PIPELINE")
    print("=========================")

    for step_name, script_path in STEPS:

        print(f"\nRunning: {step_name}")
        print("-------------------------")

        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(ROOT)
        )

        if result.returncode != 0:
            print("Pipeline stopped:", step_name)
            return

        print(step_name, "completed.")

    print("\nALL PIPELINE STEPS COMPLETED")
    print("Check results/ and data/processed/ for reports.")


if __name__ == "__main__":
    run_pipeline()
