
import cv2
import numpy as np
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]



def order_points(points):

    points = np.asarray(points, dtype="float32")

    center = np.mean(points, axis=0)

    angles = np.arctan2(
        points[:, 1] - center[1],
        points[:, 0] - center[0]
    )

    ordered = points[np.argsort(angles)]

    start_index = np.argmin(
        ordered[:, 0] + ordered[:, 1]
    )

    ordered = np.roll(
        ordered,
        -start_index,
        axis=0
    )

    return ordered.astype("float32")



def correct_perspective(image, corners):

    ordered = order_points(corners)

    destination = np.array([
        [0, 0],
        [199, 0],
        [199, 199],
        [0, 199]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(
        ordered,
        destination
    )

    corrected = cv2.warpPerspective(
        image,
        matrix,
        (200, 200)
    )

    return corrected


def detect_dice(image_path):

    image_path = Path(image_path)

    if not image_path.is_absolute():
        image_path = ROOT / image_path

    if not image_path.is_file():
        print("Error: Image file not found.")
        return []

    image = cv2.imread(str(image_path))

    if image is None:
        print("Error: Could not read image.")
        return []

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    edges = cv2.Canny(
        blurred,
        40,
        120
    )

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

        perimeter = cv2.arcLength(
            contour,
            True
        )

        if perimeter == 0:
            continue

        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

        if len(approx) != 4:
            continue
        if not cv2.isContourConvex(approx):
            continue


        corners = approx.reshape(4, 2)

        corrected = correct_perspective(
            image,
            corners
        )

        center_x = int(np.mean(corners[:, 0]))
        center_y = int(np.mean(corners[:, 1]))

        candidates.append(
            (center_y, center_x, corners, corrected)
        )

    # Sort approximately from top to bottom, then left to right
    candidates.sort(
        key=lambda item: (item[0], item[1])
    )

    detected_images = []

    for index, (_, _, corners, corrected) in enumerate(
        candidates,
        start=1
    ):

        detected_images.append(corrected)
        debug_dir = ROOT / "results" / "corrected_dice"
        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(
            str(debug_dir / f"die_{index}.jpg"),
            corrected
            )

        cv2.polylines(
            image,
            [corners.astype(np.int32)],
            True,
            (0, 255, 0),
            3
        )

        center = np.mean(
            corners,
            axis=0
        ).astype(int)

        cv2.putText(
            image,
            f"Die {index}",
            tuple(center),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    output_path = ROOT / "results" / "dice_detection_output.jpg"
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(
        str(output_path),
        image
    )

    print("\nDICE DETECTION REPORT")
    print("=====================")
    print("Detected possible dice:", len(detected_images))
    print("Perspective correction: applied")
    print("Output saved:", output_path)

    return detected_images
