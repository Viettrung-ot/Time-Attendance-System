import cv2
from ultralytics import YOLO
from pathlib import Path
from services.face_types import FaceDetection
import torch

class HaarFaceDetector:
    def __init__(self, cascade_path):
        self.enabled = cascade_path is not None
        self.face_cascade = None

        if not self.enabled:
            return

        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise RuntimeError(f"Failed to load cascade from {cascade_path}")


    def detect(self, frame_rgb):
        if not self.enabled:
            return []

        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(60, 60),
        )

        normalized_faces = []
        for (x, y, w, h) in faces:
            normalized_faces.append(
                FaceDetection(int(x), int(y), int(w), int(h), 1.0))

        return normalized_faces

class YoloFaceDetector:
    def __init__(self, model_path, confidence=0.5, input_size=320):
        model_path = Path(model_path)

        if not model_path.is_file():
            raise FileNotFoundError(f"YOLO model not found: {model_path}")

        self.enabled = True
        self.model_path = model_path
        self.confidence = confidence
        self.input_size = input_size
        self.model = YOLO(str(model_path))

    def detect(self, frame_rgb):
        with torch.inference_mode():
            results = self.model.predict(
                frame_rgb,
                imgsz=self.input_size,
                conf=self.confidence,
                verbose=False,
            )

        faces = []

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                
                x = int(x1)
                y = int(y1)
                w = int(x2 - x1)
                h = int(y2 - y1)

                face = FaceDetection(x, y, w, h, conf).clamped(
                    frame_rgb.shape[1],
                    frame_rgb.shape[0],
                )

                if face.is_valid:
                    faces.append(face)
        
        return faces

def create_detector(backend, cascade_path, yolo_model_path, yolo_confidence, yolo_input_size):
    if backend == "yolo":
        return YoloFaceDetector(yolo_model_path, yolo_confidence, yolo_input_size)

    if backend == "haar":
        return HaarFaceDetector(cascade_path)

    raise ValueError(f"Unsupported detector backend: {backend}")
