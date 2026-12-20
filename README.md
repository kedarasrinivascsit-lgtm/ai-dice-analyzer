# 🎲 AI Dice Analyzer & Opaque-Cup Physics Predictor

An end-to-end computer vision and 3D rigid-body physics application built with **Python, OpenCV, NumPy, and Streamlit**. It detects multiple dice in real time, tracks individual die identities across frames, recognizes validated top-face pip counts, and predicts rolls inside an opaque cup from 1–2 feet away using 3D motion tracking and Monte Carlo physics simulation.

---

## Project Architecture

```text
ai-diece-prediction/
├── app.py                              # Main Streamlit web application
├── evaluate_real_world.py              # Real-world accuracy & speed benchmark tool
├── requirements.txt                    # Python dependencies
├── README.md                           # Final release documentation
│
├── src/
│   ├── dice_detection/
│   │   ├── dice_detector.py            # Static & frame-level dice detection
│   │   ├── live_detector.py            # Real-time contour, geometry & pip filtering
│   │   ├── live_tracker.py             # Persistent multi-dice IoU/centroid tracking
│   │   └── face_recognizer.py          # Perspective-aware top-face pip recognition
│   │
│   ├── physics/
│   │   └── cup_shake_predictor.py      # 3D cup motion tracker & Monte Carlo roll simulator
│   │
│   └── video/
│       ├── video_metadata.py           # Video stream metadata utility
│       └── video_validator.py          # Video input validation utility
│
├── data/
│   └── raw/
│       └── synthetic_test.mp4          # Synthetic validation video
│
└── results/
    ├── synthetic_evaluation_report.csv # Synthetic baseline evaluation (100 boards / 1,000 dice)
    ├── real_world_evaluation_report.csv# Physical camera evaluation log
    ├── analysis_history.csv            # Persistent roll & image analysis history
    ├── live_crops/                     # Settled die crop snapshots
    └── live_detector_debug/            # Candidate diagnostic crops