
import cv2
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

BOARDS = [
    ROOT / "data/raw/board_images/board_029.jpg",
    ROOT / "data/raw/board_images/board_056.jpg"
]

for board_path in BOARDS:

    image = cv2.imread(str(board_path))

    if image is None:
        print("Could not load:", board_path)
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    print("\nBOARD:", board_path.name)
    print("==============================")

    found = 0

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 3000:
            continue

        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            continue

        approx = cv2.approxPolyDP(
            contour,
            0.02 * perimeter,
            True
        )

        convex = cv2.isContourConvex(approx)

        x, y, w, h = cv2.boundingRect(contour)

        print(
            f"Area={area:.1f} | "
            f"Vertices={len(approx)} | "
            f"Convex={convex} | "
            f"Bounds=({x},{y},{w},{h})"
        )

        found += 1

    print("Contours above area 3000:", found)
