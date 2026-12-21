from src.dice_detection.die_classifier import verify_and_classify_die


def recognize_face(die_image):
    if die_image is None or die_image.size == 0:
        return {"face": None, "dots": 0, "confidence": 0.0, "status": "INVALID_IMAGE"}

    is_die, face_val, conf = verify_and_classify_die(die_image, min_die_prob=0.82)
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