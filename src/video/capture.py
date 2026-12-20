
import cv2
import os
from datetime import datetime


class VideoCapture:

    def __init__(self):
        self.camera = None
        self.recording = False
        self.video_writer = None

        self.output_folder = "data/raw"
        os.makedirs(self.output_folder, exist_ok=True)

    def start_camera(self):

        self.camera = cv2.VideoCapture(0)

        if not self.camera.isOpened():
            print("Error: Camera not detected!")
            return False

        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("Camera connected successfully!")
        return True

    def start_recording(self):

        if self.camera is None:
            print("Start camera first!")
            return

        filename = datetime.now().strftime(
            "dice_experiment_%Y%m%d_%H%M%S.mp4"
        )

        filepath = os.path.join(
            self.output_folder, filename
        )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        fps = 30
        width = int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.video_writer = cv2.VideoWriter(
            filepath,
            fourcc,
            fps,
            (width, height)
        )

        if not self.video_writer.isOpened():
            print("Unable to create video file!")
            self.video_writer = None
            return

        self.recording = True
        print("Recording started:", filepath)

    def stop_recording(self):

        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None

        self.recording = False
        print("Recording saved successfully!")

    def run(self):

        if not self.start_camera():
            return

        print("\nCONTROLS")
        print("R - Start recording")
        print("S - Stop recording")
        print("Q - Exit")

        while True:

            success, frame = self.camera.read()

            if not success:
                print("Camera frame unavailable!")
                break

            cv2.imshow("AI Dice Prediction - Camera", frame)

            if self.recording and self.video_writer is not None:
                self.video_writer.write(frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("r"):
                if not self.recording:
                    self.start_recording()

            elif key == ord("s"):
                if self.recording:
                    self.stop_recording()

            elif key == ord("q"):
                break

        if self.recording:
            self.stop_recording()

        self.camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    camera = VideoCapture()
    camera.run()
