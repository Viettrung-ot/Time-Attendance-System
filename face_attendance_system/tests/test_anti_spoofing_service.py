import tempfile
import unittest
from pathlib import Path

import numpy as np

from services.anti_spoofing_service import AntiSpoofingService


class FakeInterpreter:
    def __init__(self, output_logits):
        self.output_logits = np.asarray(output_logits, dtype=np.float32)
        self.input_tensor = None
        self.invoked = False

    def allocate_tensors(self):
        return None

    def get_input_details(self):
        return [{
            "index": 7,
            "shape": np.array([1, 3, 80, 80]),
            "dtype": np.float32,
        }]

    def get_output_details(self):
        return [{"index": 11}]

    def set_tensor(self, index, tensor):
        self.input_tensor = tensor

    def invoke(self):
        self.invoked = True

    def get_tensor(self, index):
        return self.output_logits


class AntiSpoofingServiceTests(unittest.TestCase):
    def test_missing_model_is_fail_closed(self):
        service = AntiSpoofingService("does-not-exist.tflite")

        result = service.evaluate(None)

        self.assertFalse(result.is_real)
        self.assertEqual(result.status, "UNAVAILABLE")
        self.assertEqual(result.score, 0.0)

    def test_real_result_uses_bona_fide_probability(self):
        interpreter = FakeInterpreter([0.1, 0.8, 0.1])

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.tflite"
            model_path.touch()
            service = AntiSpoofingService(
                model_path,
                interpreter_factory=lambda path: interpreter,
                num_threads=2,
            )

            crop_bgr = np.zeros((120, 100, 3), dtype=np.uint8)
            result = service.evaluate(crop_bgr)

        self.assertTrue(result.is_real)
        self.assertEqual(result.status, "REAL")
        self.assertEqual(result.label, "BonaFide")
        self.assertGreaterEqual(result.score, 0.75)
        self.assertTrue(interpreter.invoked)
        self.assertEqual(interpreter.input_tensor.shape, (1, 3, 80, 80))
        self.assertEqual(interpreter.input_tensor.dtype, np.float32)

    def test_spoof_result_is_rejected(self):
        interpreter = FakeInterpreter([0.1, 0.2, 0.7])

        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.tflite"
            model_path.touch()
            service = AntiSpoofingService(
                model_path,
                interpreter_factory=lambda path: interpreter,
                num_threads=2,
            )

            crop_bgr = np.full((80, 80, 3), 128, dtype=np.uint8)
            result = service.evaluate(crop_bgr)

        self.assertFalse(result.is_real)
        self.assertEqual(result.status, "SPOOF")
        self.assertEqual(result.label, "ReplayAttack")
        self.assertLess(result.score, 0.75)

    def test_preprocessing_uses_bgr_nchw_and_scales_to_unit_range(self):
        bgr = np.zeros((80, 80, 3), dtype=np.uint8)
        bgr[:, :, 0] = 255

        tensor = AntiSpoofingService._preprocess(bgr)

        self.assertEqual(tensor.shape, (1, 3, 80, 80))
        self.assertEqual(tensor.dtype, np.float32)
        np.testing.assert_allclose(tensor[0, :, 0, 0], [1.0, 0.0, 0.0], rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
