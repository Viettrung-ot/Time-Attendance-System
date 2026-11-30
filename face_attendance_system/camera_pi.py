#!/usr/bin/env python3
import cv2
import time
import os
from picamera2 import Picamera2

from flask import Flask, Response, render_template_string


HOST = "0.0.0.0"
PORT = 5000
WIDTH = 640
HEIGHT = 480
FPS = 15

def resolve_cascade_path():
    candidates = [
        "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
        "/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml",
        os.path.join(os.path.dirname(cv2.__file__), "data", "haarcascade_frontalface_default.xml"),
        os.path.join(
            os.path.dirname(cv2.__file__),
            "..",
            "share",
            "opencv4",
            "haarcascades",
            "haarcascade_frontalface_default.xml",
        ),
    ]

    for path in candidates:
        if os.path.exists(path):
            return path

    return None

CASCADE_PATH = resolve_cascade_path()

app = Flask(__name__)
face_cascade = cv2.CascadeClassifier(CASCADE_PATH) if CASCADE_PATH else None
if face_cascade is not None and face_cascade.empty():
    raise RuntimeError(f"Cannot load face cascade: {CASCADE_PATH}")



PAGE = """<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Raspberry Pi Camera Test</title>
  <style>
    :root {
      --bg: #101418;
      --panel: #171d23;
      --text: #eef3f8;
      --muted: #aab6c2;
      --line: #2f3a45;
      --accent: #f2c94c;
    }
    body {
      margin: 0;
      min-height: 100vh;
      background:
        linear-gradient(135deg, rgba(242, 201, 76, 0.08), transparent 36%),
        radial-gradient(circle at 80% 10%, rgba(86, 156, 214, 0.14), transparent 30%),
        var(--bg);
      color: var(--text);
      font-family: Arial, sans-serif;
      display: grid;
      place-items: center;
    }
    main {
      width: min(960px, 94vw);
    }
    header {
      display: flex;
      align-items: end;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 14px;
    }
    h1 {
      margin: 0;
      font-size: 22px;
      font-weight: 700;
    }
    .status {
      margin: 6px 0 0;
      color: var(--muted);
      font-size: 14px;
    }
    .badge {
      border: 1px solid rgba(242, 201, 76, 0.55);
      color: var(--accent);
      padding: 6px 10px;
      font-size: 13px;
      background: rgba(242, 201, 76, 0.08);
    }
    .viewer {
      background: var(--panel);
      border: 1px solid var(--line);
      padding: 10px;
    }
    img {
      display: block;
      width: 100%;
      aspect-ratio: 4 / 3;
      object-fit: contain;
      background: #000;
    }
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <h1>Raspberry Pi Camera Test</h1>
        <p class="status" id="status">OpenCV pipeline tu Picamera2</p>
      </div>
      <div class="badge">Flask :5000</div>
    </header>
    <div class="viewer">
      <img src="/stream.mjpg" alt="Camera stream">
    </div>
  </main>
</body>
</html>
"""

def create_camera():
    camera_info = Picamera2.global_camera_info()
    if not camera_info:
        raise RuntimeError(
            "Picamera2 khong tim thay camera. Kiem tra cap CSI, camera interface, "
            "libcamera/rpicam va reboot Raspberry Pi."
        )

    picam2 = Picamera2()
    picam2.configure(picam2.create_preview_configuration(
        main={"size": (WIDTH, HEIGHT), "format": "RGB888"},
        lores={"size": (WIDTH // 2, HEIGHT // 2), "format": "YUV420"},
    ))
    picam2.set_controls({"FrameRate": FPS})
    picam2.start()
    return picam2

def detect_faces(frame):
    if face_cascade is None:
        return []

    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(60, 60),
    )
    return faces

def annotate_frame(frame_bgr, faces, fps):
    for (x, y, w, h) in faces:
        cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (0, 220, 120), 2)
        cv2.putText(
            frame_bgr,
            "Face",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 220, 120),
            2,
        )
  
    cv2.putText(
        frame_bgr,
        f"Faces: {len(faces)} / FPS: {fps:.1f}",
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 220, 120),
        2,
    )
    return frame_bgr

camera = None    

def generate_frames():
    pre_time = time.time()

    while True:
        frame_rgb = camera.capture_array()

        faces = detect_faces(frame_rgb)

        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        new_time = time.time()

        delta = max(new_time - pre_time, 1e-6)

        fps = 1 / delta

        pre_time = new_time

        frame_bgr = annotate_frame(frame_bgr, faces, fps)

        ret, jpeg = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ret:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
            + jpeg.tobytes()
            + b"\r\n"
        )

def mjpeg_stream():
    return generate_frames()



@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/stream.mjpg")
def stream():
    return Response(
        mjpeg_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


if __name__ == "__main__":
    if CASCADE_PATH is None:
        print("Khong tim thay Haar Cascade, stream camera van chay nhung tam tat face detection.")

    camera = create_camera()
    print(f"Camera web test dang chay: http://<IP_RASPBERRY_PI>:{PORT}")
    print("Nhan Ctrl+C de dung.")
    app.run(host=HOST, port=PORT, threaded=True)
