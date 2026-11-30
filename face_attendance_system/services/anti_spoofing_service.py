"""Face liveness inference service.

The service is intentionally independent from the frame-processing pipeline.
Until a verified model artifact is installed, every evaluation returns
``UNAVAILABLE`` and ``is_real=False`` (fail-closed).
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class LivenessResult:
    is_real: bool
    score: float
    status: str
    label: str
    probabilities: tuple = ()
    crop_shape: tuple = ()


class AntiSpoofingService:
    """Run MiniFASNet-compatible TFLite liveness inference."""

    INPUT_SIZE = (80, 80)
    INPUT_SHAPE = (1, 3, 80, 80)
    CLASS_LABELS = ("PrintAttack", "BonaFide", "ReplayAttack")
    LIVE_CLASS_INDEX = 1

    def __init__(
        self,
        model_path,
        threshold=0.75,
        interpreter_factory=None,
        num_threads=2,
    ):
        self.model_path = Path(model_path)
        self.threshold = float(threshold)
        self.interpreter_factory = interpreter_factory
        self.num_threads = int(num_threads)
        self.interpreter = None
        self.input_details = None
        self.output_details = None
        self.load_error = None

        self._load_model()

    def _load_model(self):
        if not self.model_path.is_file():
            self.load_error = f"Liveness model not found: {self.model_path}"
            return

        try:
            factory = self.interpreter_factory or self._default_interpreter
            if self.interpreter_factory is not None:
                self.interpreter = factory(str(self.model_path))
            else:
                self.interpreter = factory(str(self.model_path), self.num_threads)
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            self._validate_model_contract()
        except Exception as error:
            self.interpreter = None
            self.input_details = None
            self.output_details = None
            self.load_error = str(error)

    @staticmethod
    def _default_interpreter(model_path, num_threads):
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            try:
                from tensorflow.lite.python.interpreter import Interpreter
            except ImportError as error:
                raise RuntimeError("No TFLite interpreter is installed") from error

        return Interpreter(model_path=model_path, num_threads=num_threads)

    def _validate_model_contract(self):
        if len(self.input_details) != 1:
            raise ValueError("Liveness model must have exactly one input tensor")

        input_detail = self.input_details[0]
        input_shape = tuple(int(value) for value in input_detail["shape"])
        if input_shape != self.INPUT_SHAPE:
            raise ValueError(
                f"Unsupported liveness input shape: {input_shape}; expected {self.INPUT_SHAPE}"
            )

        if np.dtype(input_detail["dtype"]) != np.dtype(np.float32):
            raise ValueError("Liveness model input must use float32 tensors")

        if len(self.output_details) != 1:
            raise ValueError("Liveness model must have exactly one output tensor")

    def evaluate(self, face_crop_bgr):
        """Evaluate an already-cropped face in BGR format.

        The caller is responsible for producing the expanded face crop. This
        method owns resize and conversion to the model's BGR NCHW tensor.
        """

        if self.interpreter is None:
            return self._unavailable()

        if face_crop_bgr is None or not isinstance(face_crop_bgr, np.ndarray):
            return self._unavailable("Invalid face crop")

        if face_crop_bgr.size == 0 or face_crop_bgr.ndim != 3 or face_crop_bgr.shape[2] != 3:
            return self._unavailable("Invalid face crop shape")

        try:
            tensor = self._preprocess(face_crop_bgr)
            input_index = self.input_details[0]["index"]
            output_index = self.output_details[0]["index"]

            self.interpreter.set_tensor(input_index, tensor)
            self.interpreter.invoke()
            logits = np.asarray(self.interpreter.get_tensor(output_index), dtype=np.float32)
            logits = logits.reshape(-1)

            if logits.size != len(self.CLASS_LABELS):
                return self._unavailable("Unexpected liveness output size")

            probabilities = self._validate_probabilities(logits)

            class_index = int(np.argmax(probabilities))
            score = float(probabilities[self.LIVE_CLASS_INDEX])
            is_real = score >= self.threshold

            return LivenessResult(
                is_real=is_real,
                score=score,
                status="REAL" if is_real else "SPOOF",
                label=self.CLASS_LABELS[class_index],
                probabilities=tuple(float(value) for value in probabilities),
                crop_shape=tuple(int(value) for value in face_crop_bgr.shape),
            )
        except Exception as error:
            return self._unavailable(str(error))

    @staticmethod
    def _preprocess(face_crop_bgr):
        resized = cv2.resize(face_crop_bgr, AntiSpoofingService.INPUT_SIZE)
        tensor = resized.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))
        return np.expand_dims(tensor, axis=0).astype(np.float32)

    @staticmethod
    def _validate_probabilities(output):
        if not np.all(np.isfinite(output)):
            raise ValueError("Liveness output contains non-finite values")

        if np.any(output < 0.0) or not np.isclose(float(output.sum()), 1.0, atol=1e-3):
            raise ValueError("Liveness model output must be a 3-class probability vector")

        return output

    def _unavailable(self, reason=None):
        return LivenessResult(
            is_real=False,
            score=0.0,
            status="UNAVAILABLE",
            label=reason or self.load_error or "Liveness model unavailable",
        )
