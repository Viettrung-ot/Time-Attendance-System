import unittest

import numpy as np

from services.active_liveness_service import ActiveLivenessService
from services.eye_state_service import EyeMeasurement, square_crop_box
from services.face_types import FaceDetection
from services.frame_processor_service import FrameProcessorService
from services.recognition_service import select_mode
from tools.build_embeddings import model_input
from utils.face_alignment import ARCFACE_TEMPLATE, align_face, similarity_transform

FACE = FaceDetection(200, 150, 120, 150, 0.86)
POINTS = ARCFACE_TEMPLATE + (200, 150)


class AlignmentGeometryTests(unittest.TestCase):
    def test_recovers_rotation_scale_and_shift(self):
        angle = np.radians(20)
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        moved = 2.5 * ARCFACE_TEMPLATE @ rotation.T + (310, 90)
        matrix = similarity_transform(moved, ARCFACE_TEMPLATE)
        back = moved @ matrix[:, :2].T + matrix[:, 2]
        np.testing.assert_allclose(back, ARCFACE_TEMPLATE, atol=1e-6)

    def test_landmarks_land_on_the_reference_position(self):
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        points = 2.0 * ARCFACE_TEMPLATE + (150, 100)
        x, y = points[0].round().astype(int)
        image[y - 4:y + 5, x - 4:x + 5] = 255
        aligned = align_face(image, points)
        self.assertEqual(aligned.shape, (112, 112, 3))
        rows, cols = np.nonzero(aligned[..., 0] > 200)
        np.testing.assert_allclose(
            (cols.mean(), rows.mean()), ARCFACE_TEMPLATE[0], atol=1.0
        )

    def test_unusable_input_gives_none(self):
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        self.assertIsNone(align_face(image, None))
        self.assertIsNone(align_face(None, POINTS))
        self.assertIsNone(align_face(image, np.ones((5, 2))))  # all points equal

    def test_square_crop_box(self):
        self.assertEqual(square_crop_box(FaceDetection(100, 50, 40, 60), 1.5), (75, 35, 90))


class TemplateModeTests(unittest.TestCase):
    def test_templates_of_the_other_mode_are_ignored(self):
        data = {
            "old": {"embedding": [1, 0]},
            "new": {"embedding": [1, 0], "aligned": True},
        }
        with self.assertLogs("services.recognition_service", "ERROR"):
            self.assertEqual(list(select_mode(data, True)), ["new"])
        with self.assertLogs("services.recognition_service", "ERROR"):
            self.assertEqual(list(select_mode(data, False)), ["old"])


class RecordingEstimator:
    def __init__(self, points=POINTS):
        self.points = points
        self.calls = []

    def measure(self, frame_rgb, face):
        self.calls.append((frame_rgb.shape, face))
        return EyeMeasurement(0.3, 0.3, 0.3, 0.99, face_points=self.points)


class EnrollmentInputTests(unittest.TestCase):
    def test_legacy_square_image_gets_its_proportions_back(self):
        estimator = RecordingEstimator()
        self.assertEqual(
            model_input(np.zeros((112, 112, 3), dtype=np.uint8), estimator).shape,
            (112, 112, 3),
        )
        shape, face = estimator.calls[0]
        self.assertEqual(shape, (148, 112, 3))
        self.assertEqual((face.w, face.h), (80, 106))

    def test_new_image_is_used_as_is(self):
        estimator = RecordingEstimator()
        model_input(np.zeros((280, 210, 3), dtype=np.uint8), estimator)
        self.assertEqual(estimator.calls[0][0], (280, 210, 3))


class Detector:
    def detect(self, frame_rgb):
        return [FACE]


class Recognizer:
    def __init__(self):
        self.inputs = []

    def identify(self, face_rgb):
        self.inputs.append(face_rgb)
        return {"person_id": "a", "similarity": 0.9, "matched": True}


def make_processor(estimator, liveness):
    recognizer = Recognizer()
    processor = FrameProcessorService(
        None, Detector(), 80, 1, True, recognizer, 1,
        active_liveness_service=liveness, landmark_estimator=estimator,
    )
    return processor, recognizer


class ProcessorAlignmentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.frame = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)

    def test_reuses_the_landmarks_of_the_blink_challenge(self):
        estimator = RecordingEstimator()
        processor, recognizer = make_processor(
            estimator, ActiveLivenessService(eye_state_estimator=estimator)
        )
        processor.analyze_frame(self.frame)
        self.assertEqual(len(estimator.calls), 1)
        np.testing.assert_array_equal(
            recognizer.inputs[0], align_face(self.frame, POINTS)
        )

    def test_runs_the_landmark_model_without_liveness(self):
        estimator = RecordingEstimator()
        processor, recognizer = make_processor(estimator, None)
        processor.analyze_frame(self.frame)
        self.assertEqual((len(estimator.calls), len(recognizer.inputs)), (1, 1))

    def test_no_landmarks_means_no_recognition(self):
        estimator = RecordingEstimator(points=None)
        processor, recognizer = make_processor(
            estimator, ActiveLivenessService(eye_state_estimator=estimator)
        )
        for _ in range(4):
            processor.analyze_frame(self.frame)
        self.assertEqual(recognizer.inputs, [])
        self.assertEqual(processor.vote_state(), ("unknown", False))


if __name__ == "__main__":
    unittest.main()
