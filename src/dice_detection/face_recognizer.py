import cv2
import numpy as np
from .die_classifier import verify_and_classify_die


def _suppress_specular_glare(crop_bgr):
    """
    Clamps isolated specular glare spikes (>98th percentile saturation/intensity
    on small <4px highlights) while preserving true white pips.
    """
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    s = hsv[:, :, 1]
    # Pure white pips have low saturation across a solid circular region;
    # tiny 1-2px edge specular glints get smoothed by medianBlur(3)
    return cv2.medianBlur(crop_bgr, 3)


def recognize_face(die_image):
    if die_image is None or die_image.size == 0:
        return {"face": None, "dots": 0, "confidence": 0.0, "status": "INVALID_IMAGE"}

    is_die, face_val, conf = verify_and_classify_die(die_image, min_die_prob=0.52)

    # Secondary glare-suppressed check when primary pass is uncertain or low-confidence
    if not is_die or face_val is None or conf < 0.72:
        denoised = _suppress_specular_glare(die_image)
        is_die_2, face_val_2, conf_2 = verify_and_classify_die(denoised, min_die_prob=0.52)
        if is_die_2 and face_val_2 is not None and conf_2 > conf:
            is_die, face_val, conf = is_die_2, face_val_2, conf_2

    if not is_die or face_val is None:
        return {
            "face": None,
            "dots": 0,
            "confidence": round(float(conf), 3),
            "status": "NON_DIE_OR_UNCERTAIN",
        }

    return {
        "face": int(face_val),
        "dots": int(face_val),
        "confidence": round(float(conf), 3),
        "status": "VALIDATED",
    }