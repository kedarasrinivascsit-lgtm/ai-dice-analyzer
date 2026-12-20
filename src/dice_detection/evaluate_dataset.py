
import csv
from pathlib import Path
from collections import Counter

from dice_detector import detect_dice
from face_recognizer import recognize_face

ROOT = Path(__file__).resolve().parents[2]

DATASET = ROOT / "data" / "processed" / "labelled_dice_dataset.csv"

OUTPUT = ROOT / "results" / "synthetic_evaluation_report.csv"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)


def evaluate():
    with open(DATASET, "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    boards = {}

    for row in rows:
        board_id = int(row["board_id"])
        boards.setdefault(board_id, []).append(row)

    total_expected = 0
    total_detected = 0
    total_recognized = 0
    total_uncertain = 0
    total_correct = 0
    total_missed = 0
    total_extra = 0

    reports = []

    for board_id, board_rows in sorted(boards.items()):

        image_path = ROOT / board_rows[0]["board_image"]

        expected_faces = [
            int(row["expected_face"])
            for row in board_rows
        ]

        expected_counts = Counter(expected_faces)

        try:
            detected_images = detect_dice(str(image_path))

            predicted_faces = []
            uncertain = 0

            for image in detected_images:
                result = recognize_face(image)

                face = result.get("face")

                if face in range(1, 7):
                    predicted_faces.append(face)
                else:
                    uncertain += 1

            predicted_counts = Counter(predicted_faces)

            correct = sum(
                min(expected_counts[face], predicted_counts[face])
                for face in range(1, 7)
            )

            expected = len(expected_faces)
            detected = len(detected_images)
            recognized = len(predicted_faces)

            missed = max(0, expected - detected)
            extra = max(0, detected - expected)

            total_expected += expected
            total_detected += detected
            total_recognized += recognized
            total_uncertain += uncertain
            total_correct += correct
            total_missed += missed
            total_extra += extra

            reports.append({
                "board_id": board_id,
                "expected_dice": expected,
                "detected_dice": detected,
                "recognized_faces": recognized,
                "uncertain_faces": uncertain,
                "correct_face_matches": correct,
                "missed_dice": missed,
                "extra_detections": extra
            })

            print(
                f"Board {board_id}: "
                f"Expected={expected}, "
                f"Detected={detected}, "
                f"Recognized={recognized}, "
                f"Correct matches={correct}"
            )

        except Exception as error:
            print(f"Board {board_id} FAILED: {error}")

            expected = len(expected_faces)
            total_expected += expected
            total_missed += expected

            reports.append({
                "board_id": board_id,
                "expected_dice": expected,
                "detected_dice": 0,
                "recognized_faces": 0,
                "uncertain_faces": 0,
                "correct_face_matches": 0,
                "missed_dice": expected,
                "extra_detections": 0
            })

    with open(
        OUTPUT,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(reports[0].keys())
        )

        writer.writeheader()
        writer.writerows(reports)

    detection_coverage = (
        total_detected / total_expected * 100
        if total_expected else 0
    )

    face_match_accuracy = (
        total_correct / total_expected * 100
        if total_expected else 0
    )

    recognition_rate = (
        total_recognized / total_detected * 100
        if total_detected else 0
    )

    print("\nSYNTHETIC DATASET EVALUATION")
    print("============================")
    print("Boards evaluated:", len(boards))
    print("Expected dice:", total_expected)
    print("Detected dice:", total_detected)
    print("Recognized faces:", total_recognized)
    print("Uncertain faces:", total_uncertain)
    print("Correct face matches:", total_correct)
    print("Missed dice:", total_missed)
    print("Extra detections:", total_extra)

    print(f"\nDetection count ratio: {detection_coverage:.2f}%")
    print(f"Recognition rate: {recognition_rate:.2f}%")
    print(f"End-to-end face match accuracy: {face_match_accuracy:.2f}%")

    print("\nReport saved:", OUTPUT)


if __name__ == "__main__":
    evaluate()
