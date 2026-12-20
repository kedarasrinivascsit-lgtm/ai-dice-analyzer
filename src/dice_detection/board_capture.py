
import cv2
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = ROOT / "data" / "raw" / "board_images"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def capture_board():

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Could not access camera.")
        return

    print("\nDICE BOARD CAMERA")
    print("=================")
    print("Place stationary dice under the camera.")
    print("Press S to capture an image.")
    print("Press Q to quit.")

    while True:

        success, frame = camera.read()

        if not success:
            print("Error: Could not read camera frame.")
            break

        cv2.imshow("Dice Board Capture", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):

            filename = (
                "board_"
                + datetime.now().strftime("%Y%m%d_%H%M%S")
                + ".jpg"
            )

            output_path = OUTPUT_DIR / filename

            cv2.imwrite(str(output_path), frame)

            print("\nImage captured successfully.")
            print("Saved:", output_path)

        elif key == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    capture_board()
