
import sys
import csv
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT))

from src.dice_detection.dice_detector import detect_dice
from src.dice_detection.face_recognizer import recognize_face

DATASET = ROOT / "data" / "processed" / "labelled_dice_dataset.csv"

REPORT = ROOT / "results" / "synthetic_evaluation_report.csv"

OUTPUT_DIR = ROOT / "results" / "diagnostic_crops"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    with open(DATASET, "r", encoding="utf-8") as file:
        dataset = list(csv.DictReader(file))

    with open(REPORT, "r", encoding="utf-8") as file:
        reports = list(csv.DictReader(file))

    failed_boards = [
        int(row["board_id"])
        for row in reports
        if int(row["uncertain_faces"]) > 0
        or int(row["missed_dice"]) > 0
    ]

    diagnostic_rows = []

    for board_id in failed_boards:

        board_rows = sorted(
            [
                row for row in dataset
                if int(row["board_id"]) == board_id
            ],
            key=lambda row: int(row["die_id"])
        )

        image_path = ROOT / board_rows[0]["board_image"]

        print(f"\nInspecting board {board_id}")

        detected_dice = detect_dice(str(image_path))

        board_output = OUTPUT_DIR / f"board_{board_id:03d}"
        board_output.mkdir(parents=True, exist_ok=True)

        for index, die_image in enumerate(detected_dice):

            result = recognize_face(die_image)

            expected = (
                int(board_rows[index]["expected_face"])
                if index < len(board_rows)
                else None
            )

            predicted = result["face"]

            filename = (
                f"die_{index + 1:02d}_"
                f"expected_{expected}_"
                f"predicted_{predicted}.jpg"
            )

            crop_path = board_output / filename

            cv2.imwrite(str(crop_path), die_image)

            diagnostic_rows.append({
                "board_id": board_id,
                "detection_index": index + 1,
                "expected_position_face": expected,
                "predicted_face": predicted,
                "status": result["status"],
                "crop_path": str(crop_path.relative_to(ROOT))
            })

        print("Detected:", len(detected_dice))
        print("Crops saved:", board_output)

    report_path = OUTPUT_DIR / "diagnostic_report.csv"

    with open(
        report_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "board_id",
                "detection_index",
                "expected_position_face",
                "predicted_face",
                "status",
                "crop_path"
            ]
        )

        writer.writeheader()
        writer.writerows(diagnostic_rows)

    print("\nDIAGNOSTIC CROPS CREATED")
    print("========================")
    print("Failed boards:", len(failed_boards))
    print("Saved crops:", len(diagnostic_rows))
    print("Report:", report_path)


if __name__ == "__main__":
    main()
