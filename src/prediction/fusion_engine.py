
import json
import os
import math
from collections import Counter


class PredictionFusion:

    def __init__(self):

        self.physics_file = (
            "results/physics_simulations.json"
        )

        self.motion_file = (
            "results/motion_features.json"
        )

        self.output_file = (
            "results/prediction_report.json"
        )

        os.makedirs("results", exist_ok=True)

    def load_json(self, path):

        if not os.path.exists(path):
            return None

        with open(path, "r") as file:
            return json.load(file)

    def analyze_physics(self):

        results = self.load_json(
            self.physics_file
        )

        if not results:
            raise ValueError(
                "Physics simulation results missing."
            )

        faces = []

        for result in results:

            face = result.get("predicted_face")

            if face not in range(1, 7):
                raise ValueError(
                    "Invalid simulated face detected."
                )

            faces.append(face)

        counts = Counter(faces)

        total = len(faces)

        probabilities = {}

        for face in range(1, 7):

            probabilities[str(face)] = round(
                counts.get(face, 0) / total,
                4
            )

        ranked = sorted(
            probabilities.items(),
            key=lambda item: item[1],
            reverse=True
        )

        return {
            "total_simulations": total,
            "face_probabilities": probabilities,
            "most_frequent_face": int(ranked[0][0]),
            "empirical_top_share": ranked[0][1]
        }

    def analyze_motion(self):

        motion = self.load_json(
            self.motion_file
        )

        if motion is None:
            return {
                "available": False,
                "message": (
                    "No real experiment video "
                    "has been analyzed yet."
                )
            }

        return {
            "available": True,
            "average_motion": motion.get(
                "average_motion"
            ),
            "maximum_motion": motion.get(
                "maximum_motion"
            ),
            "motion_variability": motion.get(
                "motion_variability"
            ),
            "average_frame_change": motion.get(
                "average_frame_change"
            )
        }

    def calculate_entropy(self, probabilities):

        entropy = 0

        for probability in probabilities.values():

            if probability > 0:

                entropy -= (
                    probability *
                    math.log2(probability)
                )

        return round(entropy, 4)

    def generate_report(self):

        physics = self.analyze_physics()

        motion = self.analyze_motion()

        probabilities = physics[
            "face_probabilities"
        ]

        entropy = self.calculate_entropy(
            probabilities
        )

        report = {

            "project": "AI Dice Prediction System",

            "status": "EXPLORATORY",

            "video_analysis": motion,

            "physics_analysis": physics,

            "uncertainty": {

                "entropy_bits": entropy,

                "maximum_entropy_bits": round(
                    math.log2(6), 4
                ),

                "interpretation": (
                    "Distribution of simulated outcomes; "
                    "not calibrated real-world confidence."
                )
            },

            "prediction": {

                "candidate_face": physics[
                    "most_frequent_face"
                ],

                "empirical_top_share": physics[
                    "empirical_top_share"
                ],

                "validated": False

            },

            "limitations": [

                "Video motion is not yet calibrated "
                "against actual dice outcomes.",

                "Physics model is a simplified prototype.",

                "No hidden dice orientation is directly observed.",

                "Simulation frequency is not real-world "
                "prediction accuracy."

            ]

        }

        with open(
            self.output_file,
            "w"
        ) as file:

            json.dump(
                report,
                file,
                indent=4
            )

        return report

    def run(self):

        print("\nAI PREDICTION FUSION ENGINE")
        print("===========================")

        report = self.generate_report()

        print("\nVIDEO ANALYSIS")
        print("----------------")

        print(
            "Available:",
            report["video_analysis"]["available"]
        )

        print("\nPHYSICS ANALYSIS")
        print("----------------")

        for face, probability in (
            report["physics_analysis"][
                "face_probabilities"
            ].items()
        ):

            print(
                f"Face {face}: "
                f"{probability * 100:.2f}%"
            )

        print("\nEXPLORATORY CANDIDATE")

        print(
            "Candidate face:",
            report["prediction"]["candidate_face"]
        )

        print(
            "Empirical top share:",
            report["prediction"]["empirical_top_share"]
        )

        print(
            "\nValidated:",
            report["prediction"]["validated"]
        )

        print(
            "\nReport saved:",
            self.output_file
        )


if __name__ == "__main__":

    engine = PredictionFusion()

    engine.run()
