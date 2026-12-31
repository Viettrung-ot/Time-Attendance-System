"""Landmark-based face alignment for MobileFaceNet.

MobileFaceNet is trained on faces warped so that the eyes, nose and mouth
corners sit at fixed positions (the ArcFace 112x112 template). Feeding a plain
box crop instead makes different people look alike: measured 2026-12-30 on 30
images of a second person, 21/30 reached the 0.65 threshold against the first
person's templates; aligned, none did (highest score 0.46). See Plan 7.3.
"""

import cv2
import numpy as np

# ArcFace reference points for a 112x112 image: eye centres, nose tip, mouth
# corners (image left to right).
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ]
)
ALIGNED_SIZE = 112


def similarity_transform(source, target):
    """Least-squares rotation + uniform scale + shift, as a 2x3 matrix."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    s, t = source - source_mean, target - target_mean
    norm = float((s * s).sum())
    if norm <= 1e-6:
        return None
    a = float((s * t).sum()) / norm
    b = float((s[:, 0] * t[:, 1] - s[:, 1] * t[:, 0]).sum()) / norm
    matrix = np.array([[a, -b], [b, a]])
    return np.hstack([matrix, (target_mean - matrix @ source_mean)[:, None]])


def align_face(image_rgb, face_points):
    """112x112 aligned face, or None without usable landmarks.

    ``face_points``: five (x, y) points in ``image_rgb`` pixels, in the order
    of ARCFACE_TEMPLATE (EyeMeasurement.face_points).
    """
    if image_rgb is None or face_points is None:
        return None
    matrix = similarity_transform(face_points, ARCFACE_TEMPLATE)
    if matrix is None:
        return None
    return cv2.warpAffine(
        image_rgb,
        matrix,
        (ALIGNED_SIZE, ALIGNED_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
