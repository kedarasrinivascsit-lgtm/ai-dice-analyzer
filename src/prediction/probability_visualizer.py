
import json
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

REPORT_FILE = ROOT / "results" / "latest_prediction.json"


def visualize():

    if not REPORT_FILE.exists():
        print("No prediction report found.")
        return

    with open(REPORT_FILE, "r", encoding="utf-8") as file:
        report = json.load(file)

    probabilities = report.get("probabilities", {})

    faces = list(range(1, 7))

    values = [
        float(probabilities.get(str(face),
              probabilities.get(face, 0))) * 100
        for face in faces
    ]

    plt.figure(figsize=(9, 5))

    plt.bar(faces, values)

    plt.xlabel("Dice Face")
    plt.ylabel("Model Probability (%)")
    plt.title("AI Dice Prediction Probabilities")

    plt.xticks(faces)
    plt.ylim(0, 100)

    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    output = ROOT / "results" / "probability_chart.png"

    plt.savefig(output)

    print("Chart saved:", output)

    plt.show()


if __name__ == "__main__":
    visualize()
