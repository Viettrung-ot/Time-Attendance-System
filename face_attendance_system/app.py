import logging
import socket

from flask import Flask

from config import (
    HOST,
    PORT,
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    CAMERA_FPS,
    CASCADE_PATH,
    DETECTOR_BACKEND,
    JPEG_QUALITY,
    YOLO_CONFIDENCE,
    YOLO_INPUT_SIZE,
    YOLO_MODEL_PATH,
    DETECTOR_EVERY_N_FRAMES,
    SHOW_CONFIDENCE,
    validate_config,
    RECOGNITION_ENABLED,
    RECOGNIZE_EVERY_N_FRAMES,
    MIN_FACE_CONFIDENCE_FOR_RECOGNITION,
    ATTENDANCE_DB_PATH,
    FINGERPRINT_PERSON_MAP,
    ACTIVE_LIVENESS_ENABLED,
    BIOMETRIC_LOG_ENABLED,
    BIOMETRIC_LOG_DIR,
    BIOMETRIC_LOG_RETENTION_DAYS,
    BIOMETRIC_LOG_MAX_MB,
    RECOGNITION_THRESHOLD,
    RECOGNITION_TOP_K,
    STABLE_ID_WINDOW,
    STABLE_ID_THRESHOLD,
    FACE_FINGERPRINT_MATCH_WINDOW_SECONDS,
    LIVENESS_SESSION_MAX_SECONDS,
    OPENCV_NUM_THREADS,
    LIVENESS_BLINK_TARGETS,
    FACE_ALIGNMENT_ENABLED,
    LIVENESS_DEEP_CLOSED_RATIO,
    LIVENESS_MIN_FACE_RATIO,
    LIVENESS_MIN_FACE_WIDTH,
    LIVENESS_EYE_BACKEND,
    FACE_LANDMARKER_MODEL_PATH,
    ATTENDANCE_COOLDOWN_SECONDS,
    DEVICE_SECRETS_FILE,
    DEVICE_ENV_SECRETS,
    REQUIRE_LIVENESS_FOR_ATTENDANCE,
)
from services.device_auth_service import load_device_registry
from services.eye_state_service import MediaPipeEyeStateEstimator
import cv2
from services.biometric_log_service import BiometricEventLogger

from services.alert_service import AlertService
from services.attendance_service import AttendanceService
from services.recognition_service import MobileFaceNetRecognizer
from services.camera_service import CameraService
from services.detector_service import create_detector
from routes.stream_routes import register_routes
from services.frame_processor_service import FrameProcessorService
from services.identity_state_service import IdentityStateService
from services.active_liveness_service import ActiveLivenessService
from utils.logging_setup import configure_logging, install_sigterm_handler

logger = logging.getLogger("app")

def create_app():
    validate_config()
    # Must run after ultralytics is imported (services.detector_service),
    # which forces OpenCV to one thread.
    cv2.setNumThreads(OPENCV_NUM_THREADS)
    app = Flask(__name__)

    camera_service = CameraService(
        CAMERA_WIDTH,
        CAMERA_HEIGHT,
        CAMERA_FPS,
    )
    detector_service = create_detector(
        DETECTOR_BACKEND,
        CASCADE_PATH,
        YOLO_MODEL_PATH,
        YOLO_CONFIDENCE,
        YOLO_INPUT_SIZE,
    )

    recognition_service = None

    identity_state_service = IdentityStateService(
        require_liveness=REQUIRE_LIVENESS_FOR_ATTENDANCE
    )

    attendance_service = AttendanceService(
        ATTENDANCE_DB_PATH,
        FINGERPRINT_PERSON_MAP,
        cooldown_seconds=ATTENDANCE_COOLDOWN_SECONDS,
    )

    device_registry = load_device_registry(DEVICE_SECRETS_FILE, DEVICE_ENV_SECRETS)
    if not device_registry:
        logger.warning(
            "No ESP32 device secret configured; /api/log returns 503. "
            "Create %s or set ESP32_01_SECRET.",
            DEVICE_SECRETS_FILE,
        )

    if RECOGNITION_ENABLED:
        recognition_service = MobileFaceNetRecognizer()

    # One MediaPipe landmark model shared by the blink challenge and the face
    # alignment; both run in the frame processor thread.
    landmark_estimator = None
    if FACE_ALIGNMENT_ENABLED or (
        ACTIVE_LIVENESS_ENABLED and LIVENESS_EYE_BACKEND == "mediapipe"
    ):
        landmark_estimator = MediaPipeEyeStateEstimator(FACE_LANDMARKER_MODEL_PATH)

    active_liveness_service = None
    if ACTIVE_LIVENESS_ENABLED:
        # Fail-closed: a missing landmark model stops the app instead of
        # silently falling back to the weaker cascade.
        eye_state_estimator = (
            landmark_estimator if LIVENESS_EYE_BACKEND == "mediapipe" else None
        )
        active_liveness_service = ActiveLivenessService(
            session_max_seconds=LIVENESS_SESSION_MAX_SECONDS,
            blink_targets=LIVENESS_BLINK_TARGETS,
            min_face_width=LIVENESS_MIN_FACE_WIDTH,
            min_face_ratio=LIVENESS_MIN_FACE_RATIO,
            deep_closed_ratio=LIVENESS_DEEP_CLOSED_RATIO,
            eye_state_estimator=eye_state_estimator,
        )

    event_logger = BiometricEventLogger(
        BIOMETRIC_LOG_DIR,
        BIOMETRIC_LOG_ENABLED,
        retention_days=BIOMETRIC_LOG_RETENTION_DAYS,
        max_bytes=BIOMETRIC_LOG_MAX_MB * 1024 * 1024,
    )
    event_logger.log(
        "start",
        detector=DETECTOR_BACKEND,
        yolo_confidence=YOLO_CONFIDENCE,
        detector_every_n_frames=DETECTOR_EVERY_N_FRAMES,
        recognition_enabled=RECOGNITION_ENABLED,
        recognition_threshold=RECOGNITION_THRESHOLD,
        face_alignment=FACE_ALIGNMENT_ENABLED,
        recognition_top_k=RECOGNITION_TOP_K,
        recognize_every_n_frames=RECOGNIZE_EVERY_N_FRAMES,
        min_face_confidence=MIN_FACE_CONFIDENCE_FOR_RECOGNITION,
        stable_window=STABLE_ID_WINDOW,
        stable_threshold=STABLE_ID_THRESHOLD,
        face_fingerprint_window_s=FACE_FINGERPRINT_MATCH_WINDOW_SECONDS,
        active_liveness=ACTIVE_LIVENESS_ENABLED,
        opencv_threads=cv2.getNumThreads(),
        eye_backend=LIVENESS_EYE_BACKEND if ACTIVE_LIVENESS_ENABLED else None,
        blink_targets=list(LIVENESS_BLINK_TARGETS),
        min_face_width=LIVENESS_MIN_FACE_WIDTH,
        min_face_ratio=LIVENESS_MIN_FACE_RATIO,
        deep_closed_ratio=LIVENESS_DEEP_CLOSED_RATIO,
        eye_region_width=(
            active_liveness_service.EYE_REGION_WIDTH
            if active_liveness_service is not None
            else None
        ),
        liveness_session_max_s=(
            active_liveness_service.session_max_seconds
            if active_liveness_service is not None
            else None
        ),
        liveness_timeout_s=(
            active_liveness_service.CHALLENGE_TIMEOUT_SECONDS
            if active_liveness_service is not None
            else None
        ),
        registered_devices=sorted(device_registry),
        templates={
            person_id: int(templates.shape[0])
            for person_id, templates in (
                recognition_service.known_embeddings.items()
                if recognition_service is not None
                else []
            )
        },
    )

    log_startup_summary(
        active_liveness_service,
        recognition_service,
        device_registry,
        event_logger,
    )

    alert_service = AlertService(event_logger)

    frame_processor = FrameProcessorService(
        camera_service,
        detector_service,
        JPEG_QUALITY,
        DETECTOR_EVERY_N_FRAMES,
        SHOW_CONFIDENCE,
        recognition_service,
        RECOGNIZE_EVERY_N_FRAMES,
        MIN_FACE_CONFIDENCE_FOR_RECOGNITION,
        identity_state_service=identity_state_service,
        active_liveness_service=active_liveness_service,
        event_logger=event_logger,
        landmark_estimator=landmark_estimator if FACE_ALIGNMENT_ENABLED else None,
        alert_service=alert_service,
    )

    register_routes(
        app,
        frame_processor,
        attendance_service,
        identity_state_service,
        event_logger=event_logger,
        device_registry=device_registry,
        alert_service=alert_service,
    )

    return app, camera_service, detector_service, frame_processor, event_logger

def log_startup_summary(active_liveness_service, recognition_service,
                        device_registry, event_logger):
    """One line with the settings that decide whether 2FA can succeed."""
    templates = (
        {
            person_id: int(embeddings.shape[0])
            for person_id, embeddings in recognition_service.known_embeddings.items()
        }
        if recognition_service is not None
        else {}
    )
    logger.info(
        "Startup: port=%s liveness=%s(%s) recognition=%s templates=%s "
        "devices=%s biometric_log=%s",
        PORT,
        "on" if active_liveness_service is not None else "OFF",
        LIVENESS_EYE_BACKEND if active_liveness_service is not None else "-",
        "on" if recognition_service is not None else "OFF",
        templates,
        sorted(device_registry),
        event_logger.path or "off",
    )
    if REQUIRE_LIVENESS_FOR_ATTENDANCE and active_liveness_service is None:
        logger.warning(
            "Liveness is disabled but required: every fingerprint is rejected "
            "(liveness_not_passed). Unset ACTIVE_LIVENESS_ENABLED=0 to enable it."
        )
    if recognition_service is None:
        logger.warning("Face recognition is disabled: no attendance can be recorded.")


def shutdown(camera_service, frame_processor, event_logger):
    """Release the camera even if one step fails."""
    for name, step in (
        ("frame processor", frame_processor.stop),
        ("camera", camera_service.stop),
    ):
        try:
            step()
        except Exception:
            logger.exception("Error while stopping the %s", name)
    event_logger.log("stop")
    event_logger.close()
    logger.info("Stopped")


if __name__ == "__main__":
    configure_logging()
    install_sigterm_handler()
    app, camera_service, detector_service, frame_processor, event_logger = create_app()

    if not detector_service.enabled:
        logger.warning("Face detector unavailable (Haar cascade not found): detection disabled")

    try:
        camera_service.start()
        frame_processor.start()
        logger.info("Dashboard: http://%s.local:%s", socket.gethostname(), PORT)
        app.run(host=HOST, port=PORT, threaded=True, debug=False, use_reloader=False)
    finally:
        shutdown(camera_service, frame_processor, event_logger)

