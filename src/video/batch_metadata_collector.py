
import cv2
import json
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]

VIDEO_FOLDER = ROOT / "data" / "raw"
OUTPUT_FOLDER = ROOT / "data" / "processed" / "video_metadata"


def collect_metadata(video_path):

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        print("Cannot open:", video_path.name)
        return None

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(
        capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    duration = (
        frame_count / fps
        if fps > 0 else 0
    )

    capture.release()

    return {
        "video": video_path.name,
        "file_size_mb": round(
            video_path.stat().st_size / (1024 * 1024),
            3
        ),
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_seconds": round(duration, 2),
        "collected_at": datetime.now().isoformat()
    }


def run_collector():

    OUTPUT_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    extensions = [".mp4", ".avi", ".mov", ".mkv"]

    videos = [
        path for path in VIDEO_FOLDER.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    ]

    if not videos:
        print("No videos found.")
        return

    successful = 0

    for video in videos:

        print("\nCollecting:", video.name)

        metadata = collect_metadata(video)

        if metadata is None:
            continue

        output_file = OUTPUT_FOLDER / (
            video.stem + "_metadata.json"
        )

        with open(output_file, "w") as file:
            json.dump(metadata, file, indent=4)

        successful += 1

        print("FPS:", metadata["fps"])
        print("Resolution:", metadata["width"], "x", metadata["height"])
        print("Duration:", metadata["duration_seconds"], "seconds")

    print("\nMETADATA COLLECTION COMPLETE")
    print("Videos found:", len(videos))
    print("Successfully collected:", successful)


if __name__ == "__main__":
    run_collector()
