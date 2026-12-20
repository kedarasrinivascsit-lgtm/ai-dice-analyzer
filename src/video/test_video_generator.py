
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

OUTPUT = ROOT / "data" / "raw" / "synthetic_test.mp4"

WIDTH = 640
HEIGHT = 480
FPS = 30
DURATION = 10

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

writer = cv2.VideoWriter(
    str(OUTPUT),
    fourcc,
    FPS,
    (WIDTH, HEIGHT)
)

if not writer.isOpened():
    raise RuntimeError("Could not create video file.")

for frame_number in range(FPS * DURATION):

    frame = np.zeros(
        (HEIGHT, WIDTH, 3),
        dtype=np.uint8
    )

    frame[:] = (35, 35, 35)

    progress = frame_number / (FPS * DURATION)

    x = int(80 + progress * 450)
    y = int(220 + 100 * np.sin(progress * 12))

    cv2.rectangle(
        frame,
        (x, y),
        (x + 70, y + 70),
        (255, 255, 255),
        -1
    )

    cv2.putText(
        frame,
        "SYNTHETIC TEST VIDEO",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    writer.write(frame)

writer.release()

print("Synthetic video created successfully.")
print("Saved at:", OUTPUT)
print("Duration:", DURATION, "seconds")
print("FPS:", FPS)
