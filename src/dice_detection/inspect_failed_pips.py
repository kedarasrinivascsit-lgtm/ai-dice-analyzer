
import cv2
import numpy as np
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[2]

CROP_FOLDER = ROOT / "results" / "diagnostic_crops"
OUTPUT_FILE = ROOT / "results" / "diagnostic_crops" / "pip_analysis.csv"


def inspect_crop(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        return []

    image = cv2.resize(image, (200, 200))

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    roi = gray[20:180, 20:180]

    blurred = cv2.GaussianBlur(roi, (5, 5), 0)

    results = []

    for mask_name, threshold_type in [
        ("dark", cv2.THRESH_BINARY_INV),
        ("bright", cv2.THRESH_BINARY)
    ]:

        _, mask = cv2.threshold(
            blurred,
            0,
            255,
            threshold_type + cv2.THRESH_OTSU
        )

        kernel = np.ones((3, 3), np.uint8)

        cleaned = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )

        contours, _ = cv2.findContours(
            cleaned,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        valid_count = 0
        details = []

        for contour in contours:

            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)

            if perimeter == 0:
                continue

            circularity = (
                4 * np.pi * area / (perimeter ** 2)
            )

            x, y, w, h = cv2.boundingRect(contour)

            aspect_ratio = w / float(h)

            valid = (
                300 <= area <= 900
                and circularity >= 0.60
                and 0.65 <= aspect_ratio <= 1.35
                and x > 3
                and y > 3
                and x + w < 157
                and y + h < 157
            )

            if valid:
                valid_count += 1

            details.append({
                "area": round(area, 1),
                "circularity": round(circularity, 3),
                "width": w,
                "height": h,
                "valid": valid
            })

        details.sort(
            key=lambda item: item["area"],
            reverse=True
        )

        results.append({
            "mask": mask_name,
            "valid_count": valid_count,
            "contours": len(contours),
            "details": details[:10]
        })

    return results


def main():

    files = list(
        CROP_FOLDER.glob("board_*/*predicted_None*.jpg")
    )

    if not files:
        files = list(
            CROP_FOLDER.glob("board_*/*predicted_none*.jpg")
        )

    print("\nFAILED DICE PIP DIAGNOSTICS")
    print("===========================")
    print("Crops found:", len(files))

    if not files:
        print("No predicted_None crops found.")
        print("Check the diagnostic_crops folder.")
        return

    csv_rows = []

    for image_path in sorted(files):

        print("\n--------------------------------")
        print("Crop:", image_path.name)
        print("Board:", image_path.parent.name)

        results = inspect_crop(image_path)

        for result in results:

            print(
                f"\n{result['mask'].upper()} MASK:"
            )

            print("Total contours:", result["contours"])
            print("Valid pip candidates:", result["valid_count"])

            for item in result["details"]:

                print(
                    "Area:", item["area"],
                    "| Circularity:", item["circularity"],
                    "| Size:", f"{item['width']}x{item['height']}",
                    "| Valid:", item["valid"]
                )

                csv_rows.append({
                    "crop": image_path.name,
                    "board": image_path.parent.name,
                    "mask": result["mask"],
                    "area": item["area"],
                    "circularity": item["circularity"],
                    "width": item["width"],
                    "height": item["height"],
                    "valid": item["valid"]
                })

    if csv_rows:

        with open(
            OUTPUT_FILE,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=csv_rows[0].keys()
            )

            writer.writeheader()
            writer.writerows(csv_rows)

    print("\nDIAGNOSTICS COMPLETE")
    print("====================")
    print("Analyzed crops:", len(files))
    print("CSV report:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
