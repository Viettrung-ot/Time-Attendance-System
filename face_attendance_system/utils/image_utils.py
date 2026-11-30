import cv2

from services.face_types import FaceDetection

def crop_face_rgb(frame_rgb, face: FaceDetection, margin: float = 0.2):
    frame_height, frame_width = frame_rgb.shape[:2]

    margin_x = int(face.w * margin)
    margin_y = int(face.h * margin)
    
    expanded_face = FaceDetection(
        x=face.x - margin_x,
        y=face.y - margin_y,
        w=face.w + 2 * margin_x,
        h=face.h + 2 * margin_y,
        confidence=face.confidence
    ).clamped(frame_width, frame_height)

    if not expanded_face.is_valid:
        return None

    x1 = expanded_face.x
    y1 = expanded_face.y
    x2 = expanded_face.x + expanded_face.w
    y2 = expanded_face.y + expanded_face.h

    return frame_rgb[y1:y2, x1:x2]


def crop_face_scaled(frame_rgb, face: FaceDetection, scale: float = 2.7):
    """Crop a face using the MiniFASNet scale-and-center convention."""
    frame_height, frame_width = frame_rgb.shape[:2]

    if not face.is_valid or scale <= 0:
        return None

    # Keep the expanded crop inside the frame while preserving its aspect
    # ratio. This matches the official Silent-Face-Anti-Spoofing cropper.
    scale = min(
        (frame_height - 1) / face.h,
        (frame_width - 1) / face.w,
        scale,
    )
    new_width = face.w * scale
    new_height = face.h * scale
    center_x = face.x + face.w / 2.0
    center_y = face.y + face.h / 2.0

    left = center_x - new_width / 2.0
    top = center_y - new_height / 2.0
    right = center_x + new_width / 2.0
    bottom = center_y + new_height / 2.0

    if left < 0:
        right -= left
        left = 0
    if top < 0:
        bottom -= top
        top = 0
    if right > frame_width - 1:
        left -= right - frame_width + 1
        right = frame_width - 1
    if bottom > frame_height - 1:
        top -= bottom - frame_height + 1
        bottom = frame_height - 1

    left = max(0, int(left))
    top = max(0, int(top))
    right = min(frame_width - 1, int(right))
    bottom = min(frame_height - 1, int(bottom))

    if right < left or bottom < top:
        return None

    return frame_rgb[top:bottom + 1, left:right + 1]

def resize_face_for_mobilefacenet(face_rgb, size: int = 112):
    if face_rgb is None or face_rgb.size == 0:
        return None

    return cv2.resize(face_rgb, (size, size))
