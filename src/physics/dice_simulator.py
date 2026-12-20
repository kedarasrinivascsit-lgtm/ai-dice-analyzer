
import numpy as np
import random
import json
import os


class DiceSimulator:

    def __init__(self):

        self.gravity = 9.81
        self.restitution = 0.35
        self.friction = 0.25
        self.dt = 0.01

        # Standard opposite faces of a die
        self.opposite_faces = {
            1: 6,
            2: 5,
            3: 4
        }

        self.face_normals = {
            1: np.array([0, 0, 1]),
            6: np.array([0, 0, -1]),
            2: np.array([0, 1, 0]),
            5: np.array([0, -1, 0]),
            3: np.array([1, 0, 0]),
            4: np.array([-1, 0, 0])
        }

    def normalize(self, vector):

        magnitude = np.linalg.norm(vector)

        if magnitude < 1e-10:
            return np.array([1.0, 0.0, 0.0])

        return vector / magnitude

    def quaternion_multiply(self, q1, q2):

        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2

        return np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ])

    def rotation_matrix(self, q):

        w, x, y, z = q

        return np.array([
            [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]
        ])

    def update_orientation(self, q, angular_velocity):

        omega = np.array([
            0,
            *angular_velocity
        ])

        dq = self.quaternion_multiply(q, omega)

        q = q + 0.5 * dq * self.dt

        return self.normalize(q)

    def predict_top_face(self, quaternion):

        rotation = self.rotation_matrix(quaternion)

        world_up = np.array([0, 0, 1])

        best_face = None
        best_alignment = -1

        for face, normal in self.face_normals.items():

            world_normal = rotation @ normal

            alignment = np.dot(
                world_normal,
                world_up
            )

            if alignment > best_alignment:

                best_alignment = alignment
                best_face = face

        return best_face

    def simulate_trial(self, seed=None):

        rng = random.Random(seed)

        q = np.array([1.0, 0.0, 0.0, 0.0])

        velocity = np.array([
            rng.uniform(-2, 2),
            rng.uniform(-2, 2),
            rng.uniform(1, 4)
        ])

        angular_velocity = np.array([
            rng.uniform(-15, 15),
            rng.uniform(-15, 15),
            rng.uniform(-15, 15)
        ])

        position_z = 0.15

        elapsed = 0

        while elapsed < 8:

            velocity[2] -= self.gravity * self.dt

            position_z += velocity[2] * self.dt

            q = self.update_orientation(
                q,
                angular_velocity
            )

            if position_z <= 0.05:

                position_z = 0.05

                if velocity[2] < 0:

                    velocity[2] = (
                        -velocity[2] * self.restitution
                    )

                    angular_velocity *= (
                        1 - self.friction
                    )

            speed = np.linalg.norm(angular_velocity)

            if speed > 0:
                angular_velocity *= 0.995

            elapsed += self.dt

            if (
                np.linalg.norm(velocity) < 0.02
                and speed < 0.05
            ):
                break

        return {
            "predicted_face": self.predict_top_face(q),
            "final_quaternion": q.tolist(),
            "remaining_motion": float(
                np.linalg.norm(angular_velocity)
            ),
            "simulation_time": elapsed
        }

    def run_trials(self, count=100):

        results = []

        for trial in range(count):

            result = self.simulate_trial(
                seed=trial
            )

            result["trial"] = trial + 1

            results.append(result)

        return results

    def save_results(self, results):

        os.makedirs("results", exist_ok=True)

        path = "results/physics_simulations.json"

        with open(path, "w") as file:

            json.dump(
                results,
                file,
                indent=4
            )

        print("Results saved:", path)

    def self_test(self):

        print("AI DICE PHYSICS SIMULATOR")
        print("------------------------")

        results = self.run_trials(100)

        counts = {
            face: 0
            for face in range(1, 7)
        }

        for result in results:

            counts[result["predicted_face"]] += 1

        print("\nSIMULATION RESULTS")

        for face, count in counts.items():

            print(
                f"Face {face}: {count} occurrences"
            )

        print("\nTotal simulations:", len(results))

        self.save_results(results)

        print("\nSimulation completed!")


if __name__ == "__main__":

    simulator = DiceSimulator()

    simulator.self_test()
