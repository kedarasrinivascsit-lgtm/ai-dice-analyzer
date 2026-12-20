
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CROP_FOLDER = ROOT / "results" / "diagnostic_crops"

files = sorted(
    CROP_FOLDER.glob("board_*/*predicted_None*.jpg")
)

print("\nFAILED CROP PIXEL ANALYSIS")
print("==========================")
print("Total crops:", len(files))

for image_path in files[:10]:

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    roi = gray[20:180, 20:180]

    threshold, _ = cv2.threshold(
        roi,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    print("\nCrop:", image_path.name)
    print("Image dimensions:", image.shape)
    print("Minimum pixel:", np.min(roi))
    print("Maximum pixel:", np.max(roi))
    print("Mean pixel:", round(float(np.mean(roi)), 2))
    print("Standard deviation:", round(float(np.std(roi)), 2))
    print("Otsu threshold:", threshold)
    print("Pixels below threshold:", np.sum(roi <= threshold))
    print("Pixels above threshold:", np.sum(roi > threshold))

    print("Center pixel:", roi[80, 80])
    print("Corner pixel:", roi[5, 5])

print("\nPIXEL ANALYSIS COMPLETE")
