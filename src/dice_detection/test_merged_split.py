
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

BOARDS = [
    ROOT / "data" / "raw" / "board_images" / "board_029.jpg",
    ROOT / "data" / "raw" / "board_images" / "board_056.jpg"
]

OUTPUT = ROOT / "results" / "merged_split_tests"
OUTPUT.mkdir(parents=True, exist_ok=True)


def test_split(image_path):

    print("\nBOARD:", image_path.name)
    print("=" * 45)

    image = cv2.imread(str(image_path))

    if image is None:
        print("ERROR: Image not found.")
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

    for cnt in contours:

        area = cv2.contourArea(cnt)

        if area < 15000:
            continue

        hull = cv2.convexHull(cnt, returnPoints=False)

        if hull is None or len(hull) < 4:
            continue

        defects = cv2.convexityDefects(cnt, hull)

        if defects is None:
            continue

        for defect in defects.reshape(-1, 4):

            start_index, end_index, far_index, depth_value = defect

            depth = depth_value / 256.0

            if depth >= 20:
                candidates.append(
                    (depth, cnt, far_index)
                )

    if not candidates:
        print("No strong merged contour found.")
        return

    depth, cnt, far_index = max(
        candidates,
        key=lambda item: item[0]
    )

    x, y, w, h = cv2.boundingRect(cnt)

    far = cnt[far_index][0]
    cut_x = int(far[0] - x)

    mask = np.zeros((h, w), dtype=np.uint8)

    shifted = cnt.copy()
    shifted[:, 0, 0] -= x
    shifted[:, 0, 1] -= y

    cv2.drawContours(
        mask,
        [shifted],
        -1,
        255,
        cv2.FILLED
    )

    cut_x = max(1, min(w - 2, cut_x))

    cv2.line(
        mask,
        (cut_x, 0),
        (cut_x, h - 1),
        0,
        thickness=5
    )

    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    valid_components = []

    for index in range(1, count):

        area = stats[index, cv2.CC_STAT_AREA]

        if area >= 3000:
            valid_components.append(index)

    print("Strongest defect depth:", round(depth, 2))
    print("Vertical cut position:", cut_x)
    print("Valid separated regions:", len(valid_components))

    result = np.zeros((h, w, 3), dtype=np.uint8)

    for index, label in enumerate(valid_components):

        component = labels == label

        color = (
            50 + (index * 100) % 200,
            220 - (index * 60) % 180,
            80 + (index * 70) % 170
        )

        result[component] = color

        print(
            f"Region {index + 1} area:",
            stats[label, cv2.CC_STAT_AREA]
        )

    cv2.line(
        result,
        (cut_x, 0),
        (cut_x, h - 1),
        (255, 255, 255),
        2
    )

    output_path = OUTPUT / (
        image_path.stem + "_split.jpg"
    )

    cv2.imwrite(str(output_path), result)

    print("Diagnostic image:", output_path)


if __name__ == "__main__":

    for board in BOARDS:
        test_split(board)