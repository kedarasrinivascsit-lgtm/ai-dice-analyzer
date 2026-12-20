
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

BOARDS = [
    ROOT / "data" / "raw" / "board_images" / "board_029.jpg",
    ROOT / "data" / "raw" / "board_images" / "board_056.jpg"
]

OUTPUT = ROOT / "results" / "merged_contour_diagnostics"
OUTPUT.mkdir(parents=True, exist_ok=True)


def inspect_board(image_path):

    print("\nBOARD:", image_path.name)
    print("=" * 45)

    image = cv2.imread(str(image_path))

    if image is None:
        print("ERROR: Could not load image.")
        return

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    output_image = image.copy()
    merged_count = 0

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 15000:
            continue

        perimeter = cv2.arcLength(contour, True)

        approx = cv2.approxPolyDP(
            contour,
            0.02 * perimeter,
            True
        )

        if len(approx) <= 4:
            continue

        if cv2.isContourConvex(approx):
            continue

        hull = cv2.convexHull(
            contour,
            returnPoints=False
        )

        if hull is None or len(hull) < 4:
            continue

        defects = cv2.convexityDefects(contour, hull)

        if defects is None:
            continue

        merged_count += 1

        x, y, w, h = cv2.boundingRect(contour)

        print(f"\nMerged candidate {merged_count}")
        print("Area:", round(area, 2))
        print("Vertices:", len(approx))
        print("Bounds:", (x, y, w, h))
        print("Convexity defects:")

        cv2.drawContours(
            output_image,
            [contour],
            -1,
            (0, 255, 0),
            2
        )

        cv2.rectangle(
            output_image,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )

        for defect in defects.reshape(-1, 4):
            start_index, end_index, far_index, depth = defect
            start = tuple(contour[start_index][0])
            end = tuple(contour[end_index][0])
            far = tuple(contour[far_index][0])
            depth_value = depth / 256.0
            print(
        "Depth:", round(depth_value, 2),
        "| Concave point:", far
        )
            cv2.circle(
        output_image,
        far,
        6,
        (0, 0, 255),
        -1
        )
            cv2.line(
        output_image,
        start,
        end,
        (255, 255, 0),
        2
    )

    output_path = OUTPUT / (
        image_path.stem + "_defects.jpg"
    )

    cv2.imwrite(str(output_path), output_image)

    print("\nMerged candidates found:", merged_count)
    print("Diagnostic image:", output_path)


if __name__ == "__main__":

    for board in BOARDS:
        inspect_board(board)
