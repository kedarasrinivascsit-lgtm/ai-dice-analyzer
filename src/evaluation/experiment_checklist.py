
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

folders = [
    ROOT / "data" / "raw",
    ROOT / "data" / "processed",
    ROOT / "results",
]

print("\n====== EXPERIMENT READINESS CHECK ======")

for folder in folders:
    folder.mkdir(parents=True, exist_ok=True)
    print("READY:", folder.relative_to(ROOT))

print("\nBefore collecting real experiments:")

tasks = [
    "Use the same die for each experiment.",
    "Use the same cup and shaking surface.",
    "Record the complete shaking and stopping process.",
    "Keep the camera fixed.",
    "Save each video before checking the result.",
    "Record the actual upward-facing face from 1 to 6.",
    "Never modify a recorded video after logging its result.",
    "Keep later experiments separate for unbiased testing.",
]

for i, task in enumerate(tasks, 1):
    print(f"{i}. {task}")

print("\nExperiment folders are ready.")
