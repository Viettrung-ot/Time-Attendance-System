"""Enrollment quality gate for 112x112 face crops (RGB).

The YOLO face model has no landmarks, so pose is estimated from the two eyes
found by OpenCV's eye cascade:
  - exactly two eyes in the upper part of the crop (frontal, eyes open),
  - eye midpoint close to the horizontal center (small yaw),
  - eyes roughly level (small roll) and reasonably spaced.
Blur (variance of Laplacian) and mean brightness are also checked.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

MIN_SHARPNESS = 60.0
MIN_BRIGHTNESS = 60.0
MAX_BRIGHTNESS = 200.0
MAX_EYE_CENTER_OFFSET = 0.12   # |eye midpoint x - 0.5| as a fraction of width
MAX_EYE_ROLL_RATIO = 0.25      # |dy| / dx between the eye centers
MIN_EYE_DISTANCE = 0.22        # eye distance as a fraction of width

_eye_cascade = None


def _get_eye_cascade():
    global _eye_cascade
    if _eye_cascade is None:
        path = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
        _eye_cascade = cv2.CascadeClassifier(path)
        if _eye_cascade.empty():
            raise RuntimeError(f"Failed to load eye cascade: {path}")
    return _eye_cascade


@dataclass
class FaceQuality:
    ok: bool
    sharpness: float
    brightness: float
    eyes: int
    reasons: list = field(default_factory=list)


EYE_DETECTION_WIDTH = 256  # the eye cascade needs eyes of at least ~20px


def _detect_eyes(gray):
    """Return eye boxes in the coordinates of ``gray``."""
    height, width = gray.shape
    scale = max(1.0, EYE_DETECTION_WIDTH / width)
    resized = cv2.resize(
        gray,
        (int(round(width * scale)), int(round(height * scale))),
        interpolation=cv2.INTER_CUBIC,
    )
    upper = resized[: int(resized.shape[0] * 0.6), :]
    min_size = max(20, int(resized.shape[1] * 0.08))
    eyes = _get_eye_cascade().detectMultiScale(
        cv2.equalizeHist(upper),
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(min_size, min_size),
    )
    return [tuple(int(round(v / scale)) for v in eye) for eye in eyes]


def _pick_eye_pair(eyes, width):
    """Pick one eye on each side of the crop (largest on each side)."""
    left = [e for e in eyes if e[0] + e[2] / 2 < width / 2]
    right = [e for e in eyes if e[0] + e[2] / 2 >= width / 2]
    if not left or not right:
        return None
    by_area = lambda e: e[2] * e[3]
    return max(left, key=by_area), max(right, key=by_area)


def assess_face_quality(face_rgb):
    gray = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    eyes = _detect_eyes(gray)
    reasons = []

    if sharpness < MIN_SHARPNESS:
        reasons.append("blurry")
    if brightness < MIN_BRIGHTNESS:
        reasons.append("too_dark")
    if brightness > MAX_BRIGHTNESS:
        reasons.append("too_bright")

    pair = _pick_eye_pair(eyes, width)
    if pair is None:
        reasons.append("eyes_not_found")
    else:
        (lx, ly, lw, lh), (rx, ry, rw, rh) = pair
        left_center = (lx + lw / 2, ly + lh / 2)
        right_center = (rx + rw / 2, ry + rh / 2)
        dx = right_center[0] - left_center[0]
        dy = right_center[1] - left_center[1]
        mid_x = (left_center[0] + right_center[0]) / 2

        if abs(mid_x / width - 0.5) > MAX_EYE_CENTER_OFFSET:
            reasons.append("not_frontal")
        if dx <= 0 or abs(dy) / dx > MAX_EYE_ROLL_RATIO:
            reasons.append("head_tilted")
        if dx / width < MIN_EYE_DISTANCE:
            reasons.append("not_frontal")

    return FaceQuality(
        ok=not reasons,
        sharpness=sharpness,
        brightness=brightness,
        eyes=len(eyes),
        reasons=sorted(set(reasons)),
    )
