
import cv2
import numpy as np
import json
import os
import argparse


class MotionAnalyzer:

    def __init__(self):
        self.width = 640
        self.motion_threshold = 1.0

    def prepare_frame(self, frame):

        height, width = frame.shape[:2]

        new_height = int(
            height * self.width / width
        )

        frame = cv2.resize(
            frame,
            (self.width, new_height)
        )

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        return gray

    def analyze_frames(self, frames):

        if len(frames) < 2:
            raise ValueError(
                "At least two frames are required."
            )

        previous = self.prepare_frame(frames[0])

        magnitudes = []
        horizontal_motion = []
        vertical_motion = []
        frame_changes = []

        for frame in frames[1:]:

            current = self.prepare_frame(frame)

            flow = cv2.calcOpticalFlowFarneback(
                previous,
                current,
                None,
                0.5,
                3,
                15,
                3,
                5,
                1.2,
                0
            )

            magnitude, angle = cv2.cartToPolar(
                flow[..., 0],
                flow[..., 1]
            )

            magnitudes.append(
                float(np.mean(magnitude))
            )

            horizontal_motion.append(
                float(np.mean(flow[..., 0]))
            )

            vertical_motion.append(
                float(np.mean(flow[..., 1]))
            )

            difference = cv2.absdiff(
                previous,
                current
            )

            frame_changes.append(
                float(np.mean(difference))
            )

            previous = current

        motion = np.array(magnitudes)

        result = {
            "frames_analyzed": len(frames),

            "average_motion": float(
                np.mean(motion)
            ),

            "maximum_motion": float(
                np.max(motion)
            ),

            "motion_variability": float(
                np.std(motion)
            ),

            "average_horizontal_motion": float(
                np.mean(horizontal_motion)
            ),

            "average_vertical_motion": float(
                np.mean(vertical_motion)
            ),

            "average_frame_change": float(
                np.mean(frame_changes)
            ),

            "high_motion_frames": int(
                np.sum(motion > self.motion_threshold)
            ),

            "low_motion_frames": int(
                np.sum(motion <= self.motion_threshold)
            )
        }

        return result

    def analyze_video(self, video_path):

        if not os.path.exists(video_path):
            raise FileNotFoundError(
                f"Video not found: {video_path}"
            )

        camera = cv2.VideoCapture(video_path)

        if not camera.isOpened():
            raise ValueError(
                "Unable to open video."
            )

        frames = []

        while True:

            success, frame = camera.read()

            if not success:
                break

            frames.append(frame)

        camera.release()

        result = self.analyze_frames(frames)

        result["video_path"] = video_path

        os.makedirs("results", exist_ok=True)

        output_path = (
            "results/motion_features.json"
        )

        with open(
            output_path,
            "w"
        ) as file:

            json.dump(
                result,
                file,
                indent=4
            )

        print("\nVIDEO MOTION ANALYSIS")
        print("---------------------")

        for key, value in result.items():
            print(f"{key}: {value}")

        print("\nSaved:", output_path)

        return result

    def self_test(self):

        print("Running synthetic motion test...")

        frames = []

        for position in range(0, 100, 5):

            frame = np.zeros(
                (360, 640, 3),
                dtype=np.uint8
            )

            cv2.rectangle(
                frame,
                (position, 100),
                (position + 80, 180),
                (255, 255, 255),
                -1
            )

            frames.append(frame)

        result = self.analyze_frames(frames)

        print("\nSELF TEST RESULTS")
        print("-----------------")

        for key, value in result.items():
            print(f"{key}: {value}")

        print("\nMotion analyzer test completed!")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video",
        type=str,
        help="Path to an experiment video"
    )

    parser.add_argument(
        "--self-test",
        action="store_true"
    )

    args = parser.parse_args()

    analyzer = MotionAnalyzer()

    if args.self_test:

        analyzer.self_test()

    elif args.video:

        analyzer.analyze_video(args.video)

    else:

        print("Use one of these commands:")
        print("python src/video/motion_analyzer.py --self-test")
        print('python src/video/motion_analyzer.py --video "data/raw/test.mp4"')
