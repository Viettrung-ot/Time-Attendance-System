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
    eye_mouth_ratio,
    square_face_crop,
)
from services.face_types import FaceDetection

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
FACE = FaceDetection(250, 150, 120, 150, 0.9)


def m(ear, presence=1.0, face_ratio=None):
    return EyeMeasurement(
        ear=ear, ear_left=ear, ear_right=ear, presence=presence, face_ratio=face_ratio
    )


class EyeAspectRatioTests(unittest.TestCase):
    def test_ear_of_known_eye_shape(self):
        points = np.zeros((478, 3))
        # p1..p6: corners 10 px apart, lids 3 px apart
        coords = [(0, 0), (3, -1.5), (7, -1.5), (10, 0), (7, 1.5), (3, 1.5)]
        for index, (x, y) in zip(LEFT_EYE, coords):
            points[index, :2] = (x, y)
        self.assertAlmostEqual(eye_aspect_ratio(points, LEFT_EYE), 0.3)

    def test_eye_mouth_ratio_ignores_size_and_rotation_but_not_tilt(self):
        points = np.zeros((478, 3))
        points[33, :2], points[263, :2], points[13, :2] = (0, 0), (10, 0), (5, 6)
        self.assertAlmostEqual(eye_mouth_ratio(points), 0.6)
        angle = np.radians(25)
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        turned = points.copy()
        turned[:, :2] = 3 * points[:, :2] @ rotation.T
        self.assertAlmostEqual(eye_mouth_ratio(turned), 0.6)
        points[:, 1] *= 0.7  # vertical squeeze of a tilted photo
        self.assertAlmostEqual(eye_mouth_ratio(points), 0.42)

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

    def test_squeezed_face_is_not_a_blink_when_guard_is_on(self):
        for min_face_ratio, tilted_state in ((0.0, False), (0.85, None)):
            tracker = EyeStateTracker(min_face_ratio)
            for _ in range(5):
                tracker.update(m(0.20, face_ratio=0.60))
            # Tilted photo: eyes and face shrink together.
            self.assertIs(tracker.update(m(0.10, face_ratio=0.42)), tilted_state)
            self.assertAlmostEqual(tracker.relative_face_ratio, 0.70)
            # Real blink: only the eyes close.
            self.assertIs(tracker.update(m(0.05, face_ratio=0.59)), False)
            # Neither frame may change the open-eye baselines.
            self.assertAlmostEqual(tracker.baseline, 0.20)
            self.assertEqual(set(tracker.face_ratios), {0.60})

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

    def test_half_closed_eyes_are_not_a_blink_with_deep_ratio(self):
        self.service.deep_closed_ratio = 0.35
        for _ in range(5):
            self.step(0.20)
        # Narrowed to 50% as by a tilted photo: closed frames, no blink.
        for ear in (0.10, 0.10, 0.10, 0.20, 0.20, 0.20):
            result = self.step(ear)
        self.assertEqual((result.status, result.phase), ("CHALLENGE", "WAIT_CLOSE"))
        self.assertEqual(result.blink_count, 0)
        # A full blink in the same challenge still passes, also when the
        # deepest frame comes after the closure was confirmed.
        for ear in (0.12, 0.10, 0.04, 0.20, 0.20):
            result = self.step(ear)
        self.assertEqual(result.status, "PASSED")

    def test_deep_frame_before_reopening_does_not_vouch_for_a_later_blink(self):
        self.service.deep_closed_ratio = 0.35
        for _ in range(5):
            self.step(0.20)
        for ear in (0.04, 0.20, 0.10, 0.10, 0.20, 0.20):
            result = self.step(ear)
        self.assertEqual(result.status, "CHALLENGE")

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
