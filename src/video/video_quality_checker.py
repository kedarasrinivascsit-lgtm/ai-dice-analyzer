
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_FOLDER = ROOT / "data" / "processed" / "video_metadata"
OUTPUT_FILE = ROOT / "results" / "video_quality_report.json"


def check_quality():

    if not INPUT_FOLDER.is_dir():
        print("Metadata folder not found.")
        return

    files = list(INPUT_FOLDER.glob("*_metadata.json"))

    if not files:
        print("No metadata files found.")
        return

    results = []

    for file_path in files:

        try:
            with open(file_path, "r") as file:
                data = json.load(file)

        except (OSError, json.JSONDecodeError):
            print("Invalid metadata:", file_path.name)
            continue

        checks = {
            "valid_fps": data["fps"] >= 24,
            "valid_resolution": (
                data["width"] >= 320
                and data["height"] >= 240
            ),
            "valid_duration": data["duration_seconds"] >= 3,
            "valid_frames": data["frame_count"] >= 30,
            "valid_file_size": data["file_size_mb"] > 0
        }

        passed = all(checks.values())

        results.append({
            "video": data["video"],
            "checks": checks,
            "quality_status": "PASS" if passed else "FAIL"
        })

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "videos_checked": len(results),
        "passed": sum(
            item["quality_status"] == "PASS"
            for item in results
        ),
        "failed": sum(
            item["quality_status"] == "FAIL"
            for item in results
        ),
        "results": results,
        "warning": (
            "Passing technical checks does not establish "
            "that a video contains useful dice information."
        )
    }

    with open(OUTPUT_FILE, "w") as file:
        json.dump(report, file, indent=4)

    print("\nVIDEO QUALITY REPORT")
    print("--------------------")
    print("Videos checked:", report["videos_checked"])
    print("Passed:", report["passed"])
    print("Failed:", report["failed"])

    for item in results:
        print(item["video"], ":", item["quality_status"])

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    check_quality()
