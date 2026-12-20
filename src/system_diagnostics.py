
import sys
import importlib
from pathlib import Path

# Correct project root
ROOT = Path(__file__).resolve().parents[1]

print("\n====== SYSTEM DIAGNOSTICS ======")

print("Python version:", sys.version.split()[0])
print("Project directory:", ROOT)

packages = [
    "cv2",
    "numpy",
    "sklearn",
    "joblib",
    "matplotlib",
]

print("\nPACKAGE STATUS")

for package in packages:
    try:
        module = importlib.import_module(package)
        version = getattr(module, "__version__", "Installed")
        print(f"{package:15}: READY ({version})")
    except ImportError:
        print(f"{package:15}: MISSING")

print("\nPROJECT FOLDERS")

folders = [
    "data/raw",
    "data/processed",
    "src/video",
    "src/prediction",
    "src/physics",
    "src/evaluation",
    "results",
]

for folder in folders:
    path = ROOT / folder
    print(f"{folder:20}: {'READY' if path.is_dir() else 'MISSING'}")

print("\nMODEL STATUS")

model = ROOT / "models" / "dice_classifier.joblib"

print(
    "Trained model:",
    "AVAILABLE" if model.is_file() else "NOT TRAINED"
)

print("\n===============================")
