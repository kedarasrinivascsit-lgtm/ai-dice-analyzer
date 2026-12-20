
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

REPORT_FILES = {
    "motion_features": ROOT / "results" / "motion_features.json",
    "motion_phases": ROOT / "results" / "motion_phases.json",
    "stability": ROOT / "results" / "stability_report.json",
    "final_frames": ROOT / "results" / "final_frame_report.json",
    "motion_trends": ROOT / "results" / "motion_trend_report.json",
    "trend_strength": ROOT / "results" / "trend_strength_report.json"
}

OUTPUT_FILE = ROOT / "results" / "complete_motion_report.json"


def load_report(path):

    if not path.is_file():
        return None

    try:
        with open(path, "r") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        print("Could not read:", path)
        return None


def build_report():

    combined = {}
    missing_reports = []

    for name, path in REPORT_FILES.items():

        report = load_report(path)

        if report is None:
            missing_reports.append(name)
        else:
            combined[name] = report

    final_report = {
        "project": "AI Dice Prediction System",
        "report_type": "Visible Motion Analysis",
        "reports_included": list(combined.keys()),
        "missing_reports": missing_reports,
        "analysis": combined,
        "scientific_warning": (
            "These reports analyze visible video motion only. "
            "They do not reveal or predict the final face of "
            "dice hidden inside an opaque cup."
        )
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w") as file:
        json.dump(final_report, file, indent=4)

    print("\nCOMPLETE MOTION REPORT")
    print("----------------------")
    print("Reports included:", len(combined))
    print("Missing reports:", len(missing_reports))

    for name in combined:
        print("READY:", name)

    for name in missing_reports:
        print("MISSING:", name)

    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    build_report()
