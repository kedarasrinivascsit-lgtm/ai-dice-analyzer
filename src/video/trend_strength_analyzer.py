
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "results" / "motion_trend_report.json"
OUTPUT_FILE = ROOT / "results" / "trend_strength_report.json"


def analyze_strength():

    if not INPUT_FILE.is_file():
        print("Trend report not found.")
        return

    with open(INPUT_FILE, "r") as file:
        data = json.load(file)

    first = data["first_half_average_motion"]
    second = data["second_half_average_motion"]

    if first == 0:
        print("Cannot calculate percentage change.")
        return

    percentage_change = ((second - first) / first) * 100

    if percentage_change > 5:
        strength = "SIGNIFICANT INCREASE"

    elif percentage_change < -5:
        strength = "SIGNIFICANT DECREASE"

    else:
        strength = "NEARLY UNCHANGED"

    report = {
        "first_half_average": first,
        "second_half_average": second,
        "percentage_change": percentage_change,
        "trend_strength": strength,
        "warning": (
            "This is a visible motion statistic, not a dice "
            "outcome prediction."
        )
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w") as file:
        json.dump(report, file, indent=4)

    print("\nTREND STRENGTH ANALYSIS")
    print("-----------------------")
    print(json.dumps(report, indent=4))
    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    analyze_strength()
