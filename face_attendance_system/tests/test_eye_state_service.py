import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from config import FACE_LANDMARKER_MODEL_PATH
from services import active_liveness_service as liveness_module
from services.active_liveness_service import ActiveLivenessService
from services.eye_state_service import (
    LEFT_EYE,
    EyeMeasurement,
    EyeStateTracker,
    eye_aspect_ratio,
    square_face_crop,
)
from services.face_types import FaceDetection

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
FACE = FaceDetection(250, 150, 120, 150, 0.9)


def m(ear, presence=1.0):
    return EyeMeasurement(ear=ear, ear_left=ear, ear_right=ear, presence=presence)


class EyeAspectRatioTests(unittest.TestCase):
    def test_ear_of_known_eye_shape(self):
        points = np.zeros((478, 3))
        # p1..p6: corners 10 px apart, lids 3 px apart
        coords = [(0, 0), (3, -1.5), (7, -1.5), (10, 0), (7, 1.5), (3, 1.5)]
        for index, (x, y) in zip(LEFT_EYE, coords):
            points[index, :2] = (x, y)
        self.assertAlmostEqual(eye_aspect_ratio(points, LEFT_EYE), 0.3)

    def test_square_crop_is_zero_padded_at_frame_border(self):
        frame = np.full((100, 100, 3), 7, dtype=np.uint8)
        crop = square_face_crop(frame, FaceDetection(0, 0, 40, 40), 1.5)
        self.assertEqual(crop.shape, (60, 60, 3))
        self.assertEqual(crop[0, 0, 0], 0)      # padding
        self.assertEqual(crop[59, 59, 0], 7)    # image


class EyeStateTrackerTests(unittest.TestCase):
    def test_learns_baseline_then_detects_closed_and_open(self):
        tracker = EyeStateTracker()
        states = [tracker.update(m(0.20)) for _ in range(3)]
        self.assertEqual(states, [None, None, None])  # learning
        self.assertTrue(tracker.update(m(0.20)))
        self.assertFalse(tracker.update(m(0.08)))     # < 0.65 x 0.20
        self.assertIsNone(tracker.update(m(0.15)))    # ambiguous band
        self.assertTrue(tracker.update(m(0.19)))      # > 0.85 x 0.20

    def test_closed_frames_do_not_lower_the_baseline(self):
        tracker = EyeStateTracker()
        for _ in range(5):
            tracker.update(m(0.20))
        for _ in range(20):
            self.assertFalse(tracker.update(m(0.05)))
        self.assertAlmostEqual(tracker.baseline, 0.20)

    def test_low_presence_or_missing_measurement_is_ambiguous(self):
        tracker = EyeStateTracker()
        for _ in range(5):
            tracker.update(m(0.20))
        self.assertIsNone(tracker.update(m(0.05, presence=0.1)))
        self.assertIsNone(tracker.update(None))

    def test_static_photo_jitter_never_reads_closed(self):
        rng = np.random.default_rng(0)
        tracker = EyeStateTracker()
        states = [tracker.update(m(0.20 * (1 + rng.normal(0, 0.05)))) for _ in range(300)]
        self.assertNotIn(False, states)


class ScriptedEstimator:
    def __init__(self):
        self.ear = 0.2

    def measure(self, frame_rgb, face):
        return m(self.ear)


class MediaPipeLivenessTests(unittest.TestCase):
    def setUp(self):
        self.estimator = ScriptedEstimator()
        self.service = ActiveLivenessService(
            blink_targets=(1,), eye_state_estimator=self.estimator
        )
        self.now = 1000.0

    def step(self, ear):
        self.estimator.ear = ear
        self.now += 0.2
        with mock.patch.object(liveness_module.time, "monotonic", return_value=self.now):
            return self.service.update(FRAME, FACE, face_count=1)

    def test_real_blink_passes(self):
        for _ in range(5):
            result = self.step(0.20)
        self.assertEqual(result.status, "CHALLENGE")
        self.assertEqual(result.ear_baseline, 0.2)
        for ear in (0.06, 0.05, 0.20, 0.21):
            result = self.step(ear)
        self.assertEqual(result.status, "PASSED")

    def test_ambiguous_frames_do_not_break_a_blink(self):
        for _ in range(5):
            self.step(0.20)
        for ear in (0.06, 0.15, 0.05, 0.15, 0.20, 0.20):
            result = self.step(ear)
        self.assertEqual(result.status, "PASSED")

    def test_constant_ear_never_passes(self):
        for _ in range(60):
            result = self.step(0.20)
        self.assertNotEqual(result.status, "PASSED")


@unittest.skipUnless(
    Path(FACE_LANDMARKER_MODEL_PATH).is_file()
    and Path("datasets/faces/trung/0015.jpg").is_file(),
    "landmark model or local enrollment image not available",
)
class MediaPipeModelSmokeTests(unittest.TestCase):
    def test_real_model_measures_an_open_eye(self):
        import cv2
        from services.eye_state_service import MediaPipeEyeStateEstimator

        image = cv2.cvtColor(cv2.imread("datasets/faces/trung/0015.jpg"), cv2.COLOR_BGR2RGB)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[100:324, 200:424] = cv2.resize(image, (224, 224))
        face = FaceDetection(232, 132, 160, 160, 0.9)  # face inside the 20% margin

        measurement = MediaPipeEyeStateEstimator(FACE_LANDMARKER_MODEL_PATH).measure(frame, face)

        self.assertGreater(measurement.presence, 0.9)
        self.assertTrue(0.1 < measurement.ear < 0.45, measurement.ear)


if __name__ == "__main__":
    unittest.main()
