
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[2])
)

from src.dice_detection.dice_detector import detect_dice
from src.dice_detection.face_recognizer import recognize_face
from src.dice_detection.frequency_analyzer import analyze_frequency


def analyze_board(image_path):

    detected_dice = detect_dice(image_path)

    if not detected_dice:
        print("No possible dice detected.")
        return

    face_results = []
    uncertain = 0

    for index, die_image in enumerate(
        detected_dice,
        start=1
    ):

        result = recognize_face(die_image)

        print(f"\nDie {index}:")
        print("Detected face:", result["face"])
        print("Status:", result["status"])

        if result["face"] is not None:
            face_results.append(result["face"])
        else:
            uncertain += 1

    print("\nRECOGNITION SUMMARY")
    print("===================")
    print("Detected dice:", len(detected_dice))
    print("Recognized dice:", len(face_results))
    print("Uncertain dice:", uncertain)

    if face_results:
        analyze_frequency(face_results)

    print("\nNote: Results are experimental and require validation.")


if __name__ == "__main__":

    print("MULTIPLE DICE BOARD ANALYZER")
    print("============================")

    image_path = input(
        "Enter board image path: "
    ).strip().strip('"')

    analyze_board(image_path)
