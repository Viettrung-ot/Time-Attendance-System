from picamera2 import Picamera2
import threading

class CameraService:
    def __init__(self, width, height, fps):
        self.width = width
        self.height = height
        self.fps = fps
        self.camera = None
        self.lock = threading.Lock()

    def start(self):
        if self.camera is not None:
            return

        if not Picamera2.global_camera_info():
            raise RuntimeError("Picamera khong tim thay camera")    

        camera = Picamera2()
        camera.configure(camera.create_preview_configuration(
            # Picamera2 BGR888 is returned as RGB channel order in the numpy array.
            main={"size": (self.width, self.height), "format": "BGR888"},
        ))
        camera.set_controls({"FrameRate": self.fps})
        camera.start()

        self.camera = camera

    def capture_frame_rgb(self):
        if self.camera is None:
            raise RuntimeError("CameraService is not started")

        with self.lock:
            return self.camera.capture_array()

    def stop(self):
        if self.camera is None:
            return

        camera =self.camera
        self.camera = None

        try:
            camera.stop()
        finally:
            camera.close()
