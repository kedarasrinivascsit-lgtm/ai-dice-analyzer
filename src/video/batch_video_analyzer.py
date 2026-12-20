
import cv2
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

VIDEO_FOLDER = ROOT / "data" / "raw"
OUTPUT_FOLDER = ROOT / "data" / "processed" / "motion_features"


def analyze_video(video_path):

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        print("Cannot open:", video_path.name)
        return None

    previous = None
    motion_values = []
    frame_count = 0

    while True:

        success, frame = capture.read()

        if not success:
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.resize(gray, (320, 240))

        if previous is not None:

            difference = cv2.absdiff(
                previous,
                gray
            )

            motion_values.append(
                float(difference.mean())
            )

        previous = gray
        frame_count += 1

    capture.release()

    if not motion_values:
        print("Insufficient frames:", video_path.name)
        return None

    values = np.array(motion_values)

    return {
        "video": video_path.name,
        "frames_analyzed": frame_count,
        "average_motion": float(np.mean(values)),
        "maximum_motion": float(np.max(values)),
        "minimum_motion": float(np.min(values)),
        "motion_variability": float(np.std(values))
    }


def run_batch():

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

        print("\nAnalyzing:", video.name)

        result = analyze_video(video)

        if result is None:
            continue

        output_file = OUTPUT_FOLDER / (
            video.stem + "_motion.json"
        )

        with open(output_file, "w") as file:
            json.dump(result, file, indent=4)

        successful += 1

        print("Average motion:", result["average_motion"])
        print("Saved:", output_file)

    print("\nBATCH ANALYSIS COMPLETE")
    print("Videos found:", len(videos))
    print("Successfully analyzed:", successful)


if __name__ == "__main__":
    run_batch()
