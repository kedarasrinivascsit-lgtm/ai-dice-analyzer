
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

BOARD = ROOT / "data" / "raw" / "board_images" / "board_056.jpg"



def order_points(points):

    points = np.asarray(points, dtype="float32")

    center = np.mean(points, axis=0)

    angles = np.arctan2(
        points[:, 1] - center[1],
        points[:, 0] - center[0]
    )

    ordered = points[np.argsort(angles)]

    # Start with the top-left corner
    start_index = np.argmin(
        ordered[:, 0] + ordered[:, 1]
    )

    ordered = np.roll(
        ordered,
        -start_index,
        axis=0
    )

    return ordered.astype("float32")



def inspect():

    image = cv2.imread(str(BOARD))

    if image is None:
        print("Could not load:", BOARD)
        return

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, 40, 120)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 7000:
            continue

        perimeter = cv2.arcLength(contour, True)

        if perimeter == 0:
            continue

        approx = cv2.approxPolyDP(
            contour,
            0.02 * perimeter,
            True
        )

        if len(approx) != 4:
            continue

        if not cv2.isContourConvex(approx):
            continue

        points = approx.reshape(4, 2).astype("float32")
        rect = order_points(points)

        candidates.append((area, rect))

    candidates.sort(
        key=lambda item: (
            np.mean(item[1][:, 1]),
            np.mean(item[1][:, 0])
        )
    )

    print("\nPERSPECTIVE TRANSFORMATION REPORT")
    print("================================")
    print("Candidates:", len(candidates))

    for index, (area, rect) in enumerate(candidates, start=1):

        print(f"\nDie candidate {index}")
        print("Contour area:", round(area, 2))
        print("Ordered corners:")
        print(rect.astype(int))

        tl, tr, br, bl = rect

        width = max(
            np.linalg.norm(br - bl),
            np.linalg.norm(tr - tl)
        )

        height = max(
            np.linalg.norm(tr - br),
            np.linalg.norm(tl - bl)
        )

        print("Estimated width:", round(float(width), 2))
        print("Estimated height:", round(float(height), 2))

        destination = np.array([
            [0, 0],
            [199, 0],
            [199, 199],
            [0, 199]
        ], dtype="float32")

        matrix = cv2.getPerspectiveTransform(
            rect,
            destination
        )

        warped = cv2.warpPerspective(
            image,
            matrix,
            (200, 200)
        )

        gray_warped = cv2.cvtColor(
            warped,
            cv2.COLOR_BGR2GRAY
        )

        print(
            "Warped pixel range:",
            int(gray_warped.min()),
            "to",
            int(gray_warped.max())
        )

        print(
            "Warped standard deviation:",
            round(float(gray_warped.std()), 2)
        )

        output = ROOT / "results" / f"perspective_candidate_{index}.jpg"

        cv2.imwrite(str(output), warped)

        print("Saved:", output)


if __name__ == "__main__":
    inspect()
