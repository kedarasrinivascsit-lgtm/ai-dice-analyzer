
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

VIDEO_FILE = ROOT / "data" / "raw" / "synthetic_test.mp4"
OUTPUT_FILE = ROOT / "results" / "motion_graph.png"


def visualize_motion():

    if not VIDEO_FILE.is_file():
        print("Video not found:", VIDEO_FILE)
        return

    capture = cv2.VideoCapture(str(VIDEO_FILE))

    if not capture.isOpened():
        print("Could not open video.")
        return

    previous = None
    motion_values = []
    frame_numbers = []

    frame_number = 0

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

            motion = float(difference.mean())

            motion_values.append(motion)
            frame_numbers.append(frame_number)

        previous = gray
        frame_number += 1

    capture.release()

    if not motion_values:
        print("No motion data available.")
        return

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.figure(figsize=(10, 5))

    plt.plot(frame_numbers, motion_values)

    plt.xlabel("Frame Number")
    plt.ylabel("Average Pixel Difference")

    plt.title("Video Motion Over Time")

    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(OUTPUT_FILE)

    print("Motion graph saved:", OUTPUT_FILE)

    plt.show()


if __name__ == "__main__":
    visualize_motion()
