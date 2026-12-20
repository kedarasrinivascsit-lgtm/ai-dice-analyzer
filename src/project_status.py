
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]

CHECKS = {
    "Motion analyzer": ROOT / "src/video/motion_analyzer.py",
    "Physics simulator": ROOT / "src/physics/dice_simulator.py",
    "Fusion engine": ROOT / "src/prediction/fusion_engine.py",
    "Dataset builder": ROOT / "src/prediction/dataset_builder.py",
    "Model trainer": ROOT / "src/prediction/model_trainer.py",
    "Predictor": ROOT / "src/prediction/predictor.py",
    "Experiment logger": ROOT / "src/evaluation/experiment_logger.py",
    "Experiment recorder": ROOT / "src/evaluation/record_experiment.py",
    "Dataset checker": ROOT / "src/evaluation/dataset_checker.py",
}

print("\n========== AI DICE PREDICTION ==========\n")

for name, path in CHECKS.items():
    status = "READY" if path.is_file() else "MISSING"
    print(f"{name:22} : {status}")

model_path = ROOT / "models/dice_classifier.joblib"
dataset_path = ROOT / "data/processed/training_dataset.csv"
experiment_path = ROOT / "results/experiments.csv"

print("\n---------- DATA STATUS ----------")
print("Trained model:", "AVAILABLE" if model_path.exists() else "NOT TRAINED")
print("Training dataset:", "AVAILABLE" if dataset_path.exists() else "NOT BUILT")
print("Experiment log:", "AVAILABLE" if experiment_path.exists() else "NOT CREATED")

report_path = ROOT / "results/prediction_report.json"

if report_path.exists():
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        print("\nPrevious prediction report found.")
    except (json.JSONDecodeError, OSError):
        print("\nPrevious prediction report could not be read.")

print("\n========================================")
