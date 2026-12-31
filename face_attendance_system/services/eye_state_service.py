"""Eye-state estimation from MediaPipe face landmarks (eye aspect ratio).

The face box from YOLO is expanded to a square (FACE_CROP_SCALE), resized to
256x256 RGB in [0, 1] and fed to face_landmarks_detector.tflite (478 points).

EAR (Soukupova & Cech, 2016) for each eye with landmarks p1..p6:
    EAR = (|p2 - p6| + |p3 - p5|) / (2 |p1 - p4|)
An open eye of this user measures ~0.13-0.30 (narrow eyes), so a fixed
threshold is not used. EyeStateTracker adapts to the person in front of the
camera: closed = EAR below CLOSED_RATIO x open baseline, open = above
OPEN_RATIO x baseline, anything in between is ambiguous (ignored). A static
photo held still keeps a constant EAR. Tilting it changes the EAR: a simulated
pitch of ~50 degrees looked closed for 5/9 enrolled images (Plan 7.2).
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
# Outer eye corners and the inner edge of the upper lip (see face_ratio).
EYE_CORNERS = (33, 263)
UPPER_LIP = 13
NOSE_TIP = 1
MOUTH_CORNERS = (61, 291)


@dataclass(frozen=True)
class EyeMeasurement:
    ear: float            # mean of both eyes
    ear_left: float
    ear_right: float
    presence: float       # face presence probability from the model
    # Eye line to mouth distance / eye corner distance; None if not measured.
    face_ratio: object = None
    # Eye centres, nose tip and mouth corners in frame pixels, for face
    # alignment (utils/face_alignment.py); None without a reliable face.
    face_points: object = None


def eye_aspect_ratio(points, indices):
    p1, p2, p3, p4, p5, p6 = (points[index, :2] for index in indices)
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal <= 1e-6:
        return 0.0
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    return float(vertical / (2.0 * horizontal))


def eye_mouth_ratio(points):
    """Distance from the eye line to the mouth over the eye corner distance.

    A blink moves only the eyelids and keeps this ratio; tilting a photo
    squeezes the whole face and lowers it together with the EAR (Plan 7.2).
    Independent of face size and of in-plane rotation.
    """
    left, right = points[EYE_CORNERS[0], :2], points[EYE_CORNERS[1], :2]
    axis = right - left
    width = float(np.linalg.norm(axis))
    if width <= 1e-6:
        return None
    dx, dy = points[UPPER_LIP, :2] - (left + right) / 2.0
    return float(abs(axis[0] * dy - axis[1] * dx) / (width * width))


def alignment_points(points):
    """(5, 2) array: eye centres, nose tip, mouth corners."""
    return np.array(
        [
            (points[LEFT_EYE[0], :2] + points[LEFT_EYE[3], :2]) / 2.0,
            (points[RIGHT_EYE[0], :2] + points[RIGHT_EYE[3], :2]) / 2.0,
            points[NOSE_TIP, :2],
            points[MOUTH_CORNERS[0], :2],
            points[MOUTH_CORNERS[1], :2],
        ]
    )


def square_crop_box(face, scale):
    """(left, top, size) of the square region used by square_face_crop."""
    size = int(round(max(face.w, face.h) * scale))
    left = int(round(face.x + face.w / 2.0 - size / 2.0))
    top = int(round(face.y + face.h / 2.0 - size / 2.0))
    return left, top, size


def square_face_crop(frame_rgb, face, scale):
    """Square crop centred on the face box, zero-padded outside the frame."""
    left, top, size = square_crop_box(face, scale)
    if size <= 0:
        return None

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
        left, top, size = square_crop_box(face, self.FACE_CROP_SCALE)
        ear_left = eye_aspect_ratio(points, LEFT_EYE)
        ear_right = eye_aspect_ratio(points, RIGHT_EYE)
        return EyeMeasurement(
            ear=(ear_left + ear_right) / 2.0,
            ear_left=ear_left,
            ear_right=ear_right,
            presence=presence,
            face_ratio=eye_mouth_ratio(points),
            face_points=(
                alignment_points(points) * (size / self.input_size) + (left, top)
                if presence >= EyeStateTracker.MIN_PRESENCE
                else None
            ),
        )


class EyeStateTracker:
    """Adaptive open/closed decision from a stream of EAR values.

    state() returns True (open), False (closed) or None (ambiguous / not
    enough data / no reliable face).

    min_face_ratio > 0 also requires a closed frame to keep at least that
    fraction of the open-eye eye-mouth ratio; otherwise the whole face was
    squeezed (tilted photo) and the frame is ambiguous. 0 only measures.
    """

    CLOSED_RATIO = 0.65
    OPEN_RATIO = 0.85
    MIN_PRESENCE = 0.5
    BASELINE_WINDOW = 30
    BASELINE_PERCENTILE = 80
    MIN_BASELINE_SAMPLES = 3

    def __init__(self, min_face_ratio=0.0):
        self.min_face_ratio = float(min_face_ratio)
        self.values = deque(maxlen=self.BASELINE_WINDOW)
        self.face_ratios = deque(maxlen=self.BASELINE_WINDOW)
        self.baseline = None
        # face_ratio of the last frame relative to its open-eye median.
        self.relative_face_ratio = None

    def reset(self):
        self.values.clear()
        self.face_ratios.clear()
        self.baseline = None
        self.relative_face_ratio = None

    def update(self, measurement):
        self.relative_face_ratio = None
        if measurement is None or measurement.presence < self.MIN_PRESENCE:
            return None

        ear = measurement.ear
        face_ratio = measurement.face_ratio
        if face_ratio is not None and len(self.face_ratios) >= self.MIN_BASELINE_SAMPLES:
            reference = float(np.median(self.face_ratios))
            if reference > 0:
                self.relative_face_ratio = face_ratio / reference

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
            if face_ratio is not None:
                self.face_ratios.append(face_ratio)
        elif (
            self.relative_face_ratio is not None
            and self.relative_face_ratio < self.min_face_ratio
        ):
            return None
        return state
