
import cv2
import numpy as np
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "data" / "raw" / "board_images"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = ROOT / "data" / "processed" / "labelled_dice_dataset.csv"
CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

WIDTH = 1000
HEIGHT = 700
DICE_SIZE = 110

random.seed(42)
np.random.seed(42)

DICE_COLOR = (20, 20, 20)

CENTERS = [
    (150, 150), (310, 150), (470, 150),
    (630, 150), (790, 150),
    (150, 330), (310, 330), (470, 330),
    (630, 330), (790, 330)
]


def get_pip_color(dice_color):
    brightness = sum(dice_color) / 3

    if brightness < 110:
        return (255, 255, 255)

    return (0, 0, 0)


def draw_die(number, color):
    image = np.zeros(
        (DICE_SIZE, DICE_SIZE, 3),
        dtype=np.uint8
    )

    image[:] = color

    cv2.rectangle(
        image,
        (0, 0),
        (DICE_SIZE - 1, DICE_SIZE - 1),
        (255, 255, 255),
        3
    )

    positions = {
        1: [(0.5, 0.5)],
        2: [(0.25, 0.25), (0.75, 0.75)],
        3: [(0.25, 0.25), (0.5, 0.5), (0.75, 0.75)],
        4: [(0.25, 0.25), (0.75, 0.25),
            (0.25, 0.75), (0.75, 0.75)],
        5: [(0.25, 0.25), (0.75, 0.25),
            (0.5, 0.5), (0.25, 0.75),
            (0.75, 0.75)],
        6: [(0.25, 0.25), (0.75, 0.25),
            (0.25, 0.5), (0.75, 0.5),
            (0.25, 0.75), (0.75, 0.75)]
    }

    for px, py in positions[number]:
        center = (
            int(DICE_SIZE * px),
            int(DICE_SIZE * py)
        )

        cv2.circle(
            image,
            center,
            8,
            get_pip_color(color),
            -1
        )

    return image


def place_rotated_die(board, number, center, color):
    die = draw_die(number, color)

    half = DICE_SIZE / 2

    source = np.float32([
        [0, 0],
        [DICE_SIZE - 1, 0],
        [DICE_SIZE - 1, DICE_SIZE - 1],
        [0, DICE_SIZE - 1]
    ])

    angle = random.uniform(-75, 75)
    radians = np.deg2rad(angle)

    rotation = np.array([
        [np.cos(radians), -np.sin(radians)],
        [np.sin(radians), np.cos(radians)]
    ])

    corners = np.array([
        [-half, -half],
        [half, -half],
        [half, half],
        [-half, half]
    ])

    rotated = corners @ rotation.T
    rotated += np.random.uniform(-5, 5, (4, 2))

    destination = rotated + np.array(center)
    destination = destination.astype(np.float32)

    matrix = cv2.getPerspectiveTransform(
        source,
        destination
    )

    warped = cv2.warpPerspective(
        die,
        matrix,
        (WIDTH, HEIGHT)
    )

    mask_source = np.full(
        (DICE_SIZE, DICE_SIZE),
        255,
        dtype=np.uint8
    )

    mask = cv2.warpPerspective(
        mask_source,
        matrix,
        (WIDTH, HEIGHT)
    )

    board[mask > 0] = warped[mask > 0]


def generate_board(board_id):
    board = np.full(
        (HEIGHT, WIDTH, 3),
        (90, 90, 90),
        dtype=np.uint8
    )

    # Non-dice objects for false-positive testing
    cv2.circle(
        board,
        (900, 500),
        35,
        (0, 0, 255),
        -1
    )

    cv2.rectangle(
        board,
        (850, 550),
        (930, 620),
        (255, 0, 0),
        -1
    )

    dice_numbers = [
        random.randint(1, 6)
        for _ in range(10)
    ]

    for number, center in zip(dice_numbers, CENTERS):
        place_rotated_die(
            board,
            number,
            center,
            DICE_COLOR
        )

    output_path = OUTPUT_DIR / f"board_{board_id:03d}.jpg"

    success = cv2.imwrite(str(output_path), board)

    if not success:
        raise RuntimeError(f"Could not save image: {output_path}")

    return dice_numbers, output_path


def main():
    rows = []

    total_boards = 100
    dice_per_board = 10

    for board_id in range(1, total_boards + 1):
        dice_numbers, image_path = generate_board(board_id)

        for die_id, face in enumerate(dice_numbers, start=1):
            rows.append({
                "board_id": board_id,
                "die_id": die_id,
                "expected_face": face,
                "image_type": "synthetic",
                "board_image": str(image_path.relative_to(ROOT))
            })

        print(
            f"Generated board {board_id}/{total_boards}"
        )

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "board_id",
                "die_id",
                "expected_face",
                "image_type",
                "board_image"
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\nPAIRED SYNTHETIC DATASET CREATED")
    print("================================")
    print("Boards:", total_boards)
    print("Dice per board:", dice_per_board)
    print("Total labelled dice:", len(rows))
    print("Images folder:", OUTPUT_DIR)
    print("Labels CSV:", CSV_PATH)


if __name__ == "__main__":
    main()
