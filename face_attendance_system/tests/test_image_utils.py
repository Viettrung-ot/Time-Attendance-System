import unittest

import numpy as np

from services.face_types import FaceDetection
from utils.image_utils import crop_face_scaled


class ImageUtilsTests(unittest.TestCase):
    def test_scaled_crop_preserves_face_aspect_ratio_and_scale(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        face = FaceDetection(x=250, y=170, w=100, h=100)

        crop = crop_face_scaled(frame, face, scale=2.7)

        self.assertIsNotNone(crop)
        self.assertEqual(crop.shape[:2], (271, 271))

    def test_scaled_crop_reduces_scale_at_frame_boundary(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        face = FaceDetection(x=220, y=250, w=100, h=180)

        crop = crop_face_scaled(frame, face, scale=2.7)

        self.assertIsNotNone(crop)
        self.assertLessEqual(crop.shape[0], 480)
        self.assertLessEqual(crop.shape[1], 640)


if __name__ == "__main__":
    unittest.main()
