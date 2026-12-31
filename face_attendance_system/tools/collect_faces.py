import argparse
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    CAMERA_FPS,
    CASCADE_PATH,
    DETECTOR_BACKEND,
    YOLO_MODEL_PATH,
    YOLO_CONFIDENCE,
    YOLO_INPUT_SIZE,
    DATASET_DIR,
    FACE_CROP_MARGIN,
    FACE_CROP_SIZE,
    MIN_FACE_CONFIDENCE_FOR_RECOGNITION,
    validate_config,
)

from services.camera_service import CameraService
from services.detector_service import create_detector
from utils.face_quality import assess_face_quality
from utils.image_utils import crop_face_rgb, resize_face_for_mobilefacenet

QUALITY_HINTS = {
    "blurry": "giu yen dau",
    "too_dark": "can them anh sang",
    "too_bright": "anh sang qua manh",
    "eyes_not_found": "nhin thang camera, mo mat",
    "not_frontal": "quay mat thang vao camera",
    "head_tilted": "giu dau thang, khong nghieng",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--person-id", required=True)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--delay", type=float, default=0.5)
    parser.add_argument(
        "--skip-quality",
        action="store_true",
        help="Save every detected face without the pose/blur/brightness gate",
    )
    return parser.parse_args()


def next_image_index(output_dir):
    """Continue numbering after existing images instead of overwriting them."""
    indices = [
        int(path.stem)
        for path in output_dir.glob("*.jpg")
        if path.stem.isdigit()
    ]
    return max(indices, default=0) + 1
def select_best_face(faces):
    if not faces:
        return None

    return max(faces, key=lambda face: face.confidence)

def main():
    args = parse_args()
    validate_config()

    if args.person_id.startswith(("_", ".")) or "/" in args.person_id:
        raise SystemExit(
            "person-id must not start with '_' or '.' (reserved for archives) "
            "and must not contain '/'"
        )

    output_dir = DATASET_DIR / args.person_id
    output_dir.mkdir(parents=True, exist_ok=True)

    camera_service = CameraService(
        CAMERA_WIDTH,
        CAMERA_HEIGHT,
        CAMERA_FPS,
    )

    detector = create_detector(
        DETECTOR_BACKEND,
        CASCADE_PATH,
        YOLO_MODEL_PATH,
        YOLO_CONFIDENCE,
        YOLO_INPUT_SIZE,
    )

    saved_count = 0
    image_index = next_image_index(output_dir)

    try:
        camera_service.start()
        print(f"Collecting faces for: {args.person_id}")
        print(f"Output dir: {output_dir}")

        while saved_count < args.count:
            frame_rgb = camera_service.capture_frame_rgb()
            faces = detector.detect(frame_rgb)
            face = select_best_face(faces)

            if face is None:
                print("No face detected")
                time.sleep(args.delay)
                continue

            if face.confidence < MIN_FACE_CONFIDENCE_FOR_RECOGNITION:
                print(f"Face confidence too low: {face.confidence:.2f}")
                time.sleep(args.delay)
                continue

            # Saved at camera resolution with the original proportions: the
            # face alignment of build_embeddings.py needs both.
            face_image = crop_face_rgb(frame_rgb, face, FACE_CROP_MARGIN)
            face_crop = resize_face_for_mobilefacenet(face_image, FACE_CROP_SIZE)

            if face_crop is None:
                print("Invalid face crop")
                time.sleep(args.delay)
                continue

            if not args.skip_quality:
                quality = assess_face_quality(face_crop)
                if not quality.ok:
                    hints = ", ".join(QUALITY_HINTS.get(r, r) for r in quality.reasons)
                    print(
                        f"Rejected ({','.join(quality.reasons)}): {hints} "
                        f"[sharp {quality.sharpness:.0f}, bright {quality.brightness:.0f}]"
                    )
                    time.sleep(0.1)
                    continue

            saved_count += 1
            output_path = output_dir / f"{image_index:04d}.jpg"
            image_index += 1

            face_bgr = cv2.cvtColor(face_image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_path), face_bgr)

            print(f"Saved {saved_count}/{args.count}: {output_path}")
            time.sleep(args.delay)

    finally:
        camera_service.stop()

if __name__ == "__main__":
    main()