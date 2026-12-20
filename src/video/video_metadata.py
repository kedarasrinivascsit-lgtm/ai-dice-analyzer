
import cv2
import json
from pathlib import Path
from datetime import datetime


ROOT = Path(__file__).resolve().parents[2]


def analyze_metadata(video_path):

    video_path = Path(video_path)

    if not video_path.is_absolute():
        video_path = ROOT / video_path

    if not video_path.is_file():
        print("ERROR: Video file not found.")
        return None

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        print("ERROR: Cannot read video.")
        return None

    metadata = {
        "filename": video_path.name,
        "file_size_mb": round(
            video_path.stat().st_size / (1024 * 1024), 2
        ),
        "fps": capture.get(cv2.CAP_PROP_FPS),
        "frame_count": int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        ),
        "width": int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        ),
        "height": int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        ),
        "created_at": datetime.now().isoformat()
    }

    capture.release()

    fps = metadata["fps"]

    metadata["duration_seconds"] = (
        round(metadata["frame_count"] / fps, 2)
        if fps > 0 else 0
    )

    output = ROOT / "results" / "video_metadata.json"

    output.parent.mkdir(parents=True, exist_ok=True)

    with open(output, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\n====== VIDEO METADATA ======")

    for key, value in metadata.items():
        print(f"{key}: {value}")

    print("\nMetadata saved:", output)

    return metadata


if __name__ == "__main__":

    path = input("Enter video path: ").strip()

    analyze_metadata(path)
