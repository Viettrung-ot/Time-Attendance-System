import os
from pathlib import Path

import cv2

BASE_DIR = Path(__file__).resolve().parent

HOST = "0.0.0.0"
PORT = 5000

ATTENDANCE_COOLDOWN_SECONDS = 60

ATTENDANCE_DB_PATH = BASE_DIR / "data" / "attendance.sqlite3"

# Excel export (Plan Mục 9): start of the work shift used for the "late"
# column, "HH:MM" (e.g. 08:00). Empty = no late column.
WORK_START = os.getenv("WORK_START", "")

# --- ESP32 fingerprint device authentication (Plan section 4) -------------
# Per-device HMAC-SHA256 secrets. Loaded from DEVICE_SECRETS_FILE (JSON,
# git-ignored) and/or environment variables, e.g. ESP32_01_SECRET /
# ESP32_01_OLD_SECRET for "esp32-as608-01". Format of the JSON file:
#   {"esp32-as608-01": {"active_secret": "<64 hex>", "previous_secret": null}}
# Generate a secret: python -c "import secrets; print(secrets.token_hex(32))"
DEVICE_SECRETS_FILE = Path(os.getenv("DEVICE_SECRETS_FILE", BASE_DIR / "device_secrets.json"))
DEVICE_ENV_SECRETS = {
    "esp32-as608-01": ("ESP32_01_SECRET", "ESP32_01_OLD_SECRET"),
}
# Max |server time - X-Timestamp| (the ESP32 must sync time with NTP).
DEVICE_TIMESTAMP_TOLERANCE_SECONDS = 30
DEVICE_MAX_BODY_BYTES = 4096

FINGERPRINT_PERSON_MAP = {
    1: "trung",
    2: "duong",
}

# 2FA window: the fingerprint is accepted only if the matched, live face was
# last confirmed at most this many seconds before (Plan 4.4, TTL 3 s).
FACE_FINGERPRINT_MATCH_WINDOW_SECONDS = 3

# Attendance requires a passed liveness challenge. With liveness disabled
# every fingerprint is rejected (fail-closed).
REQUIRE_LIVENESS_FOR_ATTENDANCE = True

RECOGNITION_ENABLED = True

# The legacy environment variable remains supported; liveness now uses an
# active blink challenge and does not load the passive MiniFASNet model.
# Enabled by default because attendance is fail-closed without it; set
# ACTIVE_LIVENESS_ENABLED=0 to disable (e.g. for face-recognition debugging).
ACTIVE_LIVENESS_ENABLED = (
    os.getenv("ACTIVE_LIVENESS_ENABLED", os.getenv("ANTISPOOFING_ENABLED", "1"))
    == "1"
)

# Ultralytics sets OpenCV to a single thread on import. The eye cascade
# (liveness) then takes ~70 ms per frame instead of ~45 ms on a Pi 4.
OPENCV_NUM_THREADS = 4

# Eye-state backend of the blink challenge:
#   "mediapipe": eye aspect ratio from MediaPipe face landmarks (default;
#                install with tools/download_face_landmarker.py)
#   "haar"     : legacy OpenCV eye cascade (cannot see closed eyes on
#                small faces, see LIVENESS_MIN_FACE_WIDTH)
LIVENESS_EYE_BACKEND = os.getenv("LIVENESS_EYE_BACKEND", "mediapipe")
FACE_LANDMARKER_MODEL_PATH = (
    BASE_DIR / "models" / "liveness" / "face_landmarks_detector.tflite"
)

# Possible numbers of blinks requested by the challenge (chosen at random).
# Log 2026-11-21 16:36: 2-blink challenges passed 0/17, 1-blink 6/17; the
# random count adds little against video replay, so use a single blink.
LIVENESS_BLINK_TARGETS = (1,)

# The challenge only starts when the face box is at least this wide.
# Haar: the eye cascade cannot see closed eyes on small faces (face width
# < 120 px: 2/24 challenges passed, >= 160 px: 3/5, 1-blink 3/3).
# MediaPipe: provisional value, to be tuned from the eye trace log.
LIVENESS_MIN_FACE_WIDTH = 140 if LIVENESS_EYE_BACKEND == "haar" else 80

# Tilted-photo guard: a closed-eye frame only counts if the eye-mouth ratio
# keeps at least this fraction of its open-eye value ("face_ratio" of the
# "eyes" events). Measured 2026-12-29: 13 real closed-eye frames of 5 blinks
# 0.908-0.969 (one person); 68/70 closed-looking frames of simulated tilted
# photos below 0.87 (Plan 7.2). 0 = measure and log only.
LIVENESS_MIN_FACE_RATIO = float(os.getenv("LIVENESS_MIN_FACE_RATIO", "0.87"))

# Each blink also needs one closed frame with the EAR below this fraction of
# the open baseline. Measured 2026-12-29: 8 real blinks reached 0.09-0.26, the
# photo frames that got past the guard above stayed >= 0.40. Costs about 6% of
# the older genuine sessions a second blink (Plan 7.2). 0 = off.
LIVENESS_DEEP_CLOSED_RATIO = float(os.getenv("LIVENESS_DEEP_CLOSED_RATIO", "0.35"))

# How long a passed blink challenge stays valid while the same single face
# track continues (losing the face, a second face or an IoU jump resets it).
LIVENESS_SESSION_MAX_SECONDS = 20.0

# Structured JSONL log of every biometric test run (logs/biometric_*.jsonl).
# Disable with BIOMETRIC_LOG=0.
BIOMETRIC_LOG_ENABLED = os.getenv("BIOMETRIC_LOG", "1") == "1"
BIOMETRIC_LOG_DIR = BASE_DIR / "logs"
# Pruned at startup (Plan 6.3): files older than N days, then oldest files
# until the folder is under the size cap. 0 disables a limit.
BIOMETRIC_LOG_RETENTION_DAYS = int(os.getenv("BIOMETRIC_LOG_RETENTION_DAYS", "14"))
BIOMETRIC_LOG_MAX_MB = int(os.getenv("BIOMETRIC_LOG_MAX_MB", "50"))
PERF_LOG_INTERVAL_SECONDS = 5.0

MOBILEFACENET_MODEL_PATH = BASE_DIR / "models" / "recognition" / "mobilefacenet.tflite"
EMBEDDINGS_PATH = BASE_DIR / "models" / "recognition" / "embeddings.json"
DATASET_DIR = BASE_DIR / "datasets" / "faces"

FACE_CROP_SIZE = 112
FACE_CROP_MARGIN = 0.20

# Warp the face to the MobileFaceNet reference position with the MediaPipe
# landmarks before recognition (utils/face_alignment.py, Plan 7.3). The
# templates must be built in the same mode: after changing this, run
# tools/build_embeddings.py and restart. 0 = old box crop.
FACE_ALIGNMENT_ENABLED = os.getenv("FACE_ALIGNMENT_ENABLED", "1").lower() not in {
    "0", "false", "no", "off",
}

RECOGNITION_THRESHOLD = 0.65
RECOGNIZE_EVERY_N_FRAMES = 6

# Each person is enrolled with several template embeddings. The score of a
# person is the mean of the top-k template similarities, which is less noisy
# than a single max and less biased than one averaged template.
RECOGNITION_TOP_K = 3

# Enrollment images whose leave-one-out similarity to the rest of the same
# person's images is below this value (extreme pose, blur, closed eyes...)
# are excluded from the templates.
ENROLL_MIN_SIMILARITY = 0.65

STABLE_ID_WINDOW = 5
STABLE_ID_THRESHOLD = 3

MIN_FACE_CONFIDENCE_FOR_RECOGNITION = 0.70

DETECTOR_BACKEND = "yolo"

YOLO_MODEL_PATH = BASE_DIR / "models" / "yolo" / "yolov8n-face-lindevs.pt"
YOLO_CONFIDENCE = 0.5
YOLO_INPUT_SIZE = 320

DETECTOR_EVERY_N_FRAMES = 3

SHOW_CONFIDENCE = True

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 15
JPEG_QUALITY = 80

def resolve_cascade_path():
    candidates = [
        "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
        "/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml",
        os.path.join(os.path.dirname(cv2.__file__), "data", "haarcascade_frontalface_default.xml"),
    ]

    for path in candidates:
        if os.path.exists(path):
            return path

    return None

CASCADE_PATH = resolve_cascade_path()

def validate_config():
    if DETECTOR_EVERY_N_FRAMES < 1:
        raise ValueError("DETECTOR_EVERY_N_FRAMES must be >= 1")

    if LIVENESS_EYE_BACKEND not in {"mediapipe", "haar"}:
        raise ValueError(f"Unsupported LIVENESS_EYE_BACKEND: {LIVENESS_EYE_BACKEND}")

    if DETECTOR_BACKEND not in {"haar", "yolo"}:
        raise ValueError(f"Unsupported DETECTOR_BACKEND: {DETECTOR_BACKEND}")

    if DETECTOR_BACKEND == "yolo" and not YOLO_MODEL_PATH.is_file():
        raise FileNotFoundError(f"YOLO model not found at {YOLO_MODEL_PATH}")

    if FACE_FINGERPRINT_MATCH_WINDOW_SECONDS < 1:
        raise ValueError("FACE_FINGERPRINT_MATCH_WINDOW_SECONDS must be >= 1")

    if DEVICE_TIMESTAMP_TOLERANCE_SECONDS < 1:
        raise ValueError("DEVICE_TIMESTAMP_TOLERANCE_SECONDS must be >= 1")

    if not FINGERPRINT_PERSON_MAP:
        raise ValueError("FINGERPRINT_PERSON_MAP must not be empty")
