
import cv2
from pathlib import Path


class VideoValidator:

    def validate(self, video_path):

        video_path = Path(video_path)

        if not video_path.is_file():
            print("ERROR: Video file not found.")
            return False

        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            print("ERROR: Cannot open video.")
            return False

        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        capture.release()

        duration = frame_count / fps if fps > 0 else 0

        print("\n====== VIDEO VALIDATION ======")
        print("Video:", video_path.name)
        print("Frames:", frame_count)
        print("FPS:", fps)
        print("Resolution:", f"{width} x {height}")
        print("Duration:", f"{duration:.2f} seconds")

        errors = []

        if fps <= 0:
            errors.append("Invalid frame rate.")

        if frame_count < 30:
            errors.append("Video contains fewer than 30 frames.")

        if width <= 0 or height <= 0:
            errors.append("Invalid video resolution.")

        if errors:
            print("\nVALIDATION FAILED")

            for error in errors:
                print("-", error)

            return False

        print("\nVALIDATION PASSED")
        return True


if __name__ == "__main__":

    path = input("Enter video path: ").strip()

    validator = VideoValidator()
    validator.validate(path)
