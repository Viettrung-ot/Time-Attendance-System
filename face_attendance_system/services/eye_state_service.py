"""Eye-state estimation from MediaPipe face landmarks (eye aspect ratio).

The face box from YOLO is expanded to a square (FACE_CROP_SCALE), resized to
256x256 RGB in [0, 1] and fed to face_landmarks_detector.tflite (478 points).

EAR (Soukupova & Cech, 2016) for each eye with landmarks p1..p6:
    EAR = (|p2 - p6| + |p3 - p5|) / (2 |p1 - p4|)
An open eye of this user measures ~0.13-0.30 (narrow eyes), so a fixed
threshold is not used. EyeStateTracker adapts to the person in front of the
camera: closed = EAR below CLOSED_RATIO x open baseline, open = above
OPEN_RATIO x baseline, anything in between is ambiguous (ignored). A static
photo keeps a constant EAR and therefore never produces a blink.
"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tflite_runtime.interpreter import Interpreter

# MediaPipe Face Mesh indices, ordered p1..p6 (corner, top, top, corner,
# bottom, bottom) for each eye.
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)


@dataclass(frozen=True)
class EyeMeasurement:
    ear: float            # mean of both eyes
    ear_left: float
    ear_right: float
    presence: float       # face presence probability from the model


def eye_aspect_ratio(points, indices):
    p1, p2, p3, p4, p5, p6 = (points[index, :2] for index in indices)
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal <= 1e-6:
        return 0.0
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    return float(vertical / (2.0 * horizontal))


def square_face_crop(frame_rgb, face, scale):
    """Square crop centred on the face box, zero-padded outside the frame."""
    size = int(round(max(face.w, face.h) * scale))
    if size <= 0:
        return None
    center_x = face.x + face.w / 2.0
    center_y = face.y + face.h / 2.0
    left = int(round(center_x - size / 2.0))
    top = int(round(center_y - size / 2.0))

    frame_height, frame_width = frame_rgb.shape[:2]
    crop = np.zeros((size, size, 3), dtype=frame_rgb.dtype)
    src_x1, src_y1 = max(0, left), max(0, top)
    src_x2, src_y2 = min(frame_width, left + size), min(frame_height, top + size)
    if src_x2 <= src_x1 or src_y2 <= src_y1:
        return None
    crop[src_y1 - top:src_y2 - top, src_x1 - left:src_x2 - left] = (
        frame_rgb[src_y1:src_y2, src_x1:src_x2]
    )
    return crop


class MediaPipeEyeStateEstimator:
    FACE_CROP_SCALE = 1.5

    def __init__(self, model_path, num_threads=4):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Face landmark model not found: {model_path}. "
                "Run: ./.venv/bin/python tools/download_face_landmarker.py"
            )
        self.interpreter = Interpreter(model_path=str(model_path), num_threads=num_threads)
        self.interpreter.allocate_tensors()
        input_details = self.interpreter.get_input_details()[0]
        self.input_index = input_details["index"]
        self.input_size = int(input_details["shape"][1])
        outputs = self.interpreter.get_output_details()
        self.landmarks_index = outputs[0]["index"]
        self.presence_index = outputs[1]["index"]

    def measure(self, frame_rgb, face):
        crop = square_face_crop(frame_rgb, face, self.FACE_CROP_SCALE)
        if crop is None:
            return None
        tensor = cv2.resize(
            crop,
            (self.input_size, self.input_size),
            interpolation=cv2.INTER_AREA if crop.shape[0] > self.input_size else cv2.INTER_LINEAR,
        ).astype(np.float32) / 255.0
        self.interpreter.set_tensor(self.input_index, tensor[np.newaxis])
        self.interpreter.invoke()

        points = self.interpreter.get_tensor(self.landmarks_index).reshape(-1, 3)
        presence_logit = float(self.interpreter.get_tensor(self.presence_index).reshape(-1)[0])
        presence = float(1.0 / (1.0 + np.exp(-presence_logit)))
        ear_left = eye_aspect_ratio(points, LEFT_EYE)
        ear_right = eye_aspect_ratio(points, RIGHT_EYE)
        return EyeMeasurement(
            ear=(ear_left + ear_right) / 2.0,
            ear_left=ear_left,
            ear_right=ear_right,
            presence=presence,
        )


class EyeStateTracker:
    """Adaptive open/closed decision from a stream of EAR values.

    state() returns True (open), False (closed) or None (ambiguous / not
    enough data / no reliable face).
    """

    CLOSED_RATIO = 0.65
    OPEN_RATIO = 0.85
    MIN_PRESENCE = 0.5
    BASELINE_WINDOW = 30
    BASELINE_PERCENTILE = 80
    MIN_BASELINE_SAMPLES = 3

    def __init__(self):
        self.values = deque(maxlen=self.BASELINE_WINDOW)
        self.baseline = None

    def reset(self):
        self.values.clear()
        self.baseline = None

    def update(self, measurement):
        if measurement is None or measurement.presence < self.MIN_PRESENCE:
            return None

        ear = measurement.ear
        state = None
        if len(self.values) >= self.MIN_BASELINE_SAMPLES:
            self.baseline = float(np.percentile(self.values, self.BASELINE_PERCENTILE))
            if ear < self.baseline * self.CLOSED_RATIO:
                state = False
            elif ear > self.baseline * self.OPEN_RATIO:
                state = True

        # Closed-eye values would drag the open baseline down; only learn
        # from frames that are not clearly closed.
        if state is not False:
            self.values.append(ear)
        return state
