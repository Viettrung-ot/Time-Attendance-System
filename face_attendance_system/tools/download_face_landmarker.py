"""Download the MediaPipe Face Landmarker model used for blink detection.

Source : Google MediaPipe "face_landmarker.task" (float16, version 1),
         https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker
License: Apache-2.0
Only face_landmarks_detector.tflite (478 landmarks, 256x256 RGB input) is
extracted; face detection is done by YOLO.

Both the downloaded bundle and the extracted model are verified against the
SHA-256 values below (computed 2026-11-21 from the files in use). On any
mismatch nothing is installed (fail-closed).

Usage: ./.venv/bin/python tools/download_face_landmarker.py
"""

import hashlib
import io
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import FACE_LANDMARKER_MODEL_PATH

BUNDLE_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
BUNDLE_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
MEMBER = "face_landmarks_detector.tflite"
MEMBER_SHA256 = "c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    target = Path(FACE_LANDMARKER_MODEL_PATH)

    if target.is_file() and sha256(target.read_bytes()) == MEMBER_SHA256:
        print(f"Already installed and verified: {target}")
        return

    print(f"Downloading {BUNDLE_URL}")
    with urllib.request.urlopen(BUNDLE_URL, timeout=120) as response:
        bundle = response.read()

    if sha256(bundle) != BUNDLE_SHA256:
        raise SystemExit("SHA-256 mismatch for face_landmarker.task, nothing installed")

    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        model = archive.read(MEMBER)

    if sha256(model) != MEMBER_SHA256:
        raise SystemExit(f"SHA-256 mismatch for {MEMBER}, nothing installed")

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        temp.write(model)
    Path(temp.name).replace(target)
    print(f"Installed {target} ({len(model)} bytes, sha256 {MEMBER_SHA256})")


if __name__ == "__main__":
    main()
