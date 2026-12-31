import logging
from collections import Counter, deque
import threading
import time
import uuid


import cv2

from utils.face_alignment import align_face
from utils.image_utils import (
    crop_face_rgb,
    resize_face_for_mobilefacenet,
)
from config import (
    FACE_CROP_MARGIN, 
    FACE_CROP_SIZE,
    STABLE_ID_WINDOW,
    STABLE_ID_THRESHOLD,
    PERF_LOG_INTERVAL_SECONDS,
    )
from services.alert_service import AlertService
from services.biometric_log_service import NullLogger
from services.identity_state_service import (
    REASON_FACE_NOT_READY,
    REASON_LIVENESS_NOT_PASSED,
)

logger = logging.getLogger(__name__)


class FrameProcessorService:
    def __init__(
        self,
        camera_service,
        detector_service,
        jpeg_quality,
        detector_every_n_frames,
        show_confidence,
        recognition_service=None,
        recognize_every_n_frames=6,
        min_face_confidence_for_recognition=0.70,
        identity_state_service=None,
        active_liveness_service=None,
        event_logger=None,
        landmark_estimator=None,
        alert_service=None,
    ):
        if detector_every_n_frames < 1:
            raise ValueError("detector_every_n_frames must be >= 1")

        self.camera_service = camera_service
        self.detector_service = detector_service
        self.jpeg_quality = jpeg_quality
        self.detector_every_n_frames = detector_every_n_frames
        self.show_confidence = show_confidence
        self.recognition_service = recognition_service
        self.recognize_every_n_frames = recognize_every_n_frames
        self.min_face_confidence_for_recognition = min_face_confidence_for_recognition
        self.identity_state_service = identity_state_service
        self.active_liveness_service = active_liveness_service
        # Not None -> recognize landmark-aligned faces (Plan 7.3): an object
        # with measure(frame_rgb, face) -> EyeMeasurement.
        self.landmark_estimator = landmark_estimator
        self.identity_history = deque(maxlen=STABLE_ID_WINDOW)

        self.stop_event = threading.Event()
        self.condition = threading.Condition()
        self.thread = None

        self.latest_jpeg = None
        self.sequence = 0
        self.last_error = None
        self.performance = {
            "detector_ms": None,
            "liveness_ms": None,
            "recognition_ms": None,
        }
        self.last_liveness = None
        self.event_logger = event_logger or NullLogger()
        self.alert_service = alert_service or AlertService()
        self._last_logged_faces = None
        self._last_logged_liveness = None
        self._last_perf_log = 0.0

        # Per-frame analysis state (see analyze_frame).
        self._frame_index = 0
        self.latest_faces = []
        self.latest_recognition_results = {}
        self.latest_liveness_results = {}
        # First stable identity of the current liveness session. A different
        # stable identity later in the same session invalidates the session.
        self.session_person_id = None
        self.session_id = None
        self.session_passed_at = None
        # True once the locked person was recognized on a frame with closed
        # eyes: the blink then belongs to that person (see _update_liveness).
        self.blink_verified = False
        # Any closed-eye frame since the challenge started (alerts only).
        self._eyes_closed_seen = False
        # Alert code -> start time, None once raised (see _alert_if_sustained).
        self._alert_since = {}
        self._liveness_epoch = None

    def _log_faces(self, faces):
        count = len(faces)
        if count == self._last_logged_faces:
            return
        self._last_logged_faces = count
        self.event_logger.log(
            "faces",
            count=count,
            faces=[
                {"box": [f.x, f.y, f.w, f.h], "conf": round(f.confidence, 3)}
                for f in faces
            ],
        )

    def _log_liveness(self, result):
        key = (
            result.status,
            result.blink_count,
            result.blink_target,
            result.eyes_detected > 0,
        )
        if key == self._last_logged_liveness:
            return
        self._last_logged_liveness = key
        self.event_logger.log(
            "liveness",
            status=result.status,
            is_real=result.is_real,
            blink_count=result.blink_count,
            blink_target=result.blink_target,
            eyes_detected=result.eyes_detected,
        )

    def _log_perf(self, fps):
        now = time.monotonic()
        if now - self._last_perf_log < PERF_LOG_INTERVAL_SECONDS:
            return
        self._last_perf_log = now
        self.event_logger.log(
            "perf",
            fps=round(fps, 2),
            **{
                key: (round(value, 1) if value is not None else None)
                for key, value in self.performance.items()
            },
        )

    def vote_state(self):
        """(person_id, matched) of the current vote, without adding a vote.

        matched is True only when one enrolled person holds at least
        STABLE_ID_THRESHOLD votes in the window.
        """
        if not self.identity_history:
            return "unknown", False
        person_id, count = Counter(self.identity_history).most_common(1)[0]
        if person_id == "unknown" or count < STABLE_ID_THRESHOLD:
            return "unknown", False
        return person_id, True

    def get_stable_identity(self, recognition_result):
        if recognition_result is None:
            return None

        person_id = recognition_result["person_id"]

        self.identity_history.append(person_id)

        counts = Counter(self.identity_history)
        stable_person_id, stable_count = counts.most_common(1)[0]

        # Only publish a match once a person has enough votes. A raw match
        # must never leak through when the majority of the window is unknown.
        if stable_person_id == "unknown" or stable_count < STABLE_ID_THRESHOLD:
            stable_result = recognition_result.copy()
            stable_result["person_id"] = "unknown"
            stable_result["matched"] = False
            return stable_result

        stable_result = recognition_result.copy()
        stable_result["person_id"] = stable_person_id
        stable_result["matched"] = True
        return stable_result

    def annotate_frame(
        self,
        frame_bgr,
        faces,
        fps,
        show_confidence,
        recognition_results=None,
        liveness_results=None,
    ):
        if recognition_results is None:
            recognition_results = {}
        if liveness_results is None:
            liveness_results = {}

        for face_index, face in enumerate(faces):
            x = face.x
            y = face.y
            w = face.w
            h = face.h
            confidence = face.confidence
            result = recognition_results.get(face_index)

            liveness = liveness_results.get(face_index)
            box_color = (0, 220, 120)
            if liveness is not None:
                if liveness.status in {"MULTIPLE_FACES", "FAILED"}:
                    box_color = (0, 0, 255)
                elif liveness.status in {"CHALLENGE", "WAITING"}:
                    box_color = (0, 220, 255)

            cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), box_color, 2)

            label = "Face"

            if liveness is not None and liveness.status != "PASSED":
                if liveness.status == "CHALLENGE":
                    label = (
                        f"BLINK {liveness.blink_target}x "
                        f"({liveness.blink_count}/{liveness.blink_target})"
                    )
                elif liveness.status == "WAITING":
                    _, identity_ready = self.vote_state()
                    min_width = getattr(
                        self.active_liveness_service, "min_face_width", 0
                    )
                    if identity_ready and face.w < min_width:
                        label = "MOVE CLOSER"
                    elif identity_ready:
                        label = "OPEN EYES"
                    elif (
                        result is not None
                        and len(self.identity_history) >= STABLE_ID_THRESHOLD
                    ):
                        label = f"UNKNOWN {result['similarity']:.2f}"
                    else:
                        label = "IDENTIFYING"
                elif liveness.status == "MULTIPLE_FACES":
                    label = "ONE FACE ONLY"
                else:
                    label = "SHOW FACE"
            elif result is not None:
                person_id = result["person_id"]
                similarity = result["similarity"]

                if result["matched"]:
                    label = f"{person_id} {similarity:.2f}"
                else:
                    label = f"unknown {similarity:.2f}"
            elif liveness is not None:
                label = "LIVENESS OK"
            elif show_confidence:
                label = f"Face {face.confidence:.2f}"

            cv2.putText(
                frame_bgr,
                label,
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.82,
                box_color,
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

    # Liveness statuses with exactly one confident face on a continuous track:
    # the identity vote may accumulate.
    TRACKED_LIVENESS_STATUSES = frozenset({"WAITING", "CHALLENGE", "PASSED"})
    # Statuses after the challenge has started: the identity is locked.
    LOCKED_LIVENESS_STATUSES = frozenset({"CHALLENGE", "PASSED"})

    def _reset_identity(self, reason, **details):
        if (
            self.identity_history
            or self.latest_recognition_results
            or self.session_person_id is not None
        ):
            self.event_logger.log(
                "identity_reset",
                reason=reason,
                history=list(self.identity_history),
                session_person=self.session_person_id,
                passed_for_s=(
                    round(time.time() - self.session_passed_at, 2)
                    if self.session_passed_at is not None
                    else None
                ),
                **details,
            )
        self.identity_history.clear()
        self.latest_recognition_results = {}
        self.session_person_id = None
        self.session_id = None
        self.session_passed_at = None
        self.blink_verified = False
        self._eyes_closed_seen = False
        if self.identity_state_service is not None:
            self.identity_state_service.reset(REASON_FACE_NOT_READY)

    # A single misdetected frame must not raise an alert (Plan 7.4).
    MULTIPLE_FACES_ALERT_SECONDS = 1.0
    UNKNOWN_FACE_ALERT_SECONDS = 3.0

    def _alert_if_sustained(self, code, active, seconds):
        """Raise the alert once per period in which ``active`` stays true."""
        if not active:
            self._alert_since.pop(code, None)
            return
        now = time.monotonic()
        since = self._alert_since.setdefault(code, now)
        if since is not None and now - since >= seconds:
            self._alert_since[code] = None
            self.alert_service.add(code)

    def _invalidate_session(self, reason, instruction, other_person=None):
        self.alert_service.add(
            reason, person=self.session_person_id, other_person=other_person
        )
        if self.active_liveness_service is not None:
            self.active_liveness_service.invalidate(instruction)
            self.last_liveness = self.active_liveness_service.snapshot()
        self._reset_identity(reason)

    def _recognition_interval(self):
        return 2 if self.active_liveness_service is not None else self.recognize_every_n_frames

    def _update_liveness(self, frame_rgb, faces, confident_indices):
        """Run the blink challenge and enforce the identity/session binding.

        Flow on one face track (session):
          WAITING   : recognize; the challenge may only start once the vote
                      is a stable enrolled person ("recognize first").
          CHALLENGE : that person is locked as session_person_id.
                      A frame with closed eyes must be recognized as that
                      person (blink_verified), otherwise the blink came from
                      someone else (photo -> stranger blinks -> photo).
          PASSED    : only the locked person can be published.
        Any session reset (face lost, second face, IoU jump, timeout, cap,
        identity change) clears the vote and the published identity.
        """
        vote_person, vote_matched = self.vote_state()
        can_start = vote_matched and (
            self.session_person_id is None or vote_person == self.session_person_id
        )
        if len(self.identity_history) >= STABLE_ID_THRESHOLD and not vote_matched:
            waiting_instruction = "Không nhận diện được khuôn mặt"
        else:
            waiting_instruction = "Đang nhận diện khuôn mặt..."

        self._alert_if_sustained(
            "multiple_faces",
            len(confident_indices) > 1,
            self.MULTIPLE_FACES_ALERT_SECONDS,
        )
        self._alert_if_sustained(
            "face_not_recognized",
            len(confident_indices) == 1
            and len(self.identity_history) >= STABLE_ID_THRESHOLD
            and not vote_matched
            and self.session_person_id is None,
            self.UNKNOWN_FACE_ALERT_SECONDS,
        )

        liveness_started = time.perf_counter()
        if len(confident_indices) == 1:
            face_index = confident_indices[0]
            active_result = self.active_liveness_service.update(
                frame_rgb,
                faces[face_index],
                face_count=1,
                can_start_challenge=can_start,
                waiting_instruction=waiting_instruction,
            )
            self.latest_liveness_results = {face_index: active_result}
        else:
            active_result = self.active_liveness_service.update(
                frame_rgb,
                face_count=len(confident_indices),
            )
            self.latest_liveness_results = {
                index: active_result for index in confident_indices
            }

        self.performance["liveness_ms"] = (
            time.perf_counter() - liveness_started
        ) * 1000.0
        self.last_liveness = self.active_liveness_service.snapshot()
        self._log_liveness(active_result)

        status = active_result.status
        if status in ("WAITING", "CHALLENGE") and len(confident_indices) == 1:
            # Per-frame eye trace for tuning blink detection (closed-eye
            # frames, false eye detections). Only while a challenge is
            # pending, so the log stays small.
            face = faces[confident_indices[0]]
            self.event_logger.log(
                "eyes",
                status=status,
                n=active_result.eyes_detected,
                boxes=[list(box) for box in active_result.eye_boxes],
                ear=active_result.ear,
                ear_baseline=active_result.ear_baseline,
                face_ratio=active_result.face_ratio,
                blink=f"{active_result.blink_count}/{active_result.blink_target}",
                face_w=face.w,
                ms=round(self.performance["liveness_ms"], 1),
            )
        epoch_changed = (
            self._liveness_epoch is not None
            and active_result.session_epoch != self._liveness_epoch
        )
        self._liveness_epoch = active_result.session_epoch

        if status not in self.TRACKED_LIVENESS_STATUSES:
            self._reset_identity(f"liveness_{status.lower()}")
        elif epoch_changed:
            if (
                active_result.reset_reason == "challenge_timeout"
                and self.session_person_id is not None
            ):
                # A still photo never closes its eyes; a person who ran out
                # of time usually did, only too briefly (Plan 7.4).
                self.alert_service.add(
                    "challenge_incomplete"
                    if self._eyes_closed_seen
                    else "challenge_no_blink",
                    person=self.session_person_id,
                )
            self._reset_identity(
                "liveness_session_reset",
                liveness_reason=active_result.reset_reason,
                iou=active_result.reset_iou,
            )

        if status in self.LOCKED_LIVENESS_STATUSES and self.session_person_id is None:
            person, matched = self.vote_state()
            if matched:
                self.session_person_id = person
                self.session_id = uuid.uuid4().hex
                self.event_logger.log(
                    "session_locked", person=person, session_id=self.session_id
                )
            else:
                # Defense in depth: a challenge must never run without an
                # identity established on the same track before it started.
                self._invalidate_session(
                    "challenge_without_identity",
                    "Chưa nhận diện được, thực hiện lại",
                )
                return

        if status == "CHALLENGE" and active_result.eyes_detected == 0:
            self._eyes_closed_seen = True

        if active_result.phase == "WAIT_CLOSE" and active_result.eyes_detected > 0:
            # Eyes (still) open before the blink: an earlier single closed
            # frame was noise and must not vouch for a later blink.
            self.blink_verified = False

        if (
            active_result.is_real
            and self.session_passed_at is None
            and not self.blink_verified
        ):
            self._invalidate_session(
                "blink_not_by_locked_person",
                "Người chớp mắt không khớp, thực hiện lại",
            )
            self.latest_liveness_results = {}
            return

        if active_result.is_real and self.session_passed_at is None:
            self.session_passed_at = time.time()
            self.event_logger.log("session_passed", session_id=self.session_id)

        if (
            not active_result.is_real
            and status in self.TRACKED_LIVENESS_STATUSES
            and self.identity_state_service is not None
        ):
            # One face, not live (yet): keep the vote, publish nothing.
            # NO_FACE / MULTIPLE_FACES were already reset above with
            # face_not_ready; do not overwrite that reason (it drives the
            # ESP32 LCD text: "Nhin vao camera" vs "Chop mat truoc").
            self.identity_state_service.reset(REASON_LIVENESS_NOT_PASSED)

    def _face_for_recognition(self, frame_rgb, face, liveness_result):
        """112x112 model input, or None when the face cannot be used."""
        if self.landmark_estimator is None:
            face_crop = crop_face_rgb(frame_rgb, face, FACE_CROP_MARGIN)
            return resize_face_for_mobilefacenet(face_crop, FACE_CROP_SIZE)

        # The MediaPipe blink challenge already ran the landmark model on this
        # frame; without it (liveness off, Haar backend) run it here.
        points = getattr(liveness_result, "face_points", None)
        if getattr(self.active_liveness_service, "eye_state_estimator", None) is None:
            measurement = self.landmark_estimator.measure(frame_rgb, face)
            points = measurement.face_points if measurement is not None else None
        return align_face(frame_rgb, points)

    def analyze_frame(self, frame_rgb):
        """Detect -> liveness -> recognition for one frame.

        Updates latest_faces / latest_liveness_results /
        latest_recognition_results and the identity state service.
        """
        frame_index = self._frame_index
        self._frame_index += 1

        if frame_index % self.detector_every_n_frames == 0:
            detector_started = time.perf_counter()
            self.latest_faces = self.detector_service.detect(frame_rgb)
            self.performance["detector_ms"] = (
                time.perf_counter() - detector_started
            ) * 1000.0
            self._log_faces(self.latest_faces)

        faces = self.latest_faces
        # Low-confidence detections (e.g. a picture or object in the
        # background) are ignored for recognition, so they do not count for
        # the single-face rule either.
        confident_indices = [
            index
            for index, face in enumerate(faces)
            if face.confidence >= self.min_face_confidence_for_recognition
        ]

        if self.active_liveness_service is not None:
            self._update_liveness(frame_rgb, faces, confident_indices)

        # Always recognize a closed-eye frame of the challenge until the blink
        # is attributed to the locked person.
        verify_blink = any(
            result.status == "CHALLENGE"
            and result.eyes_detected == 0
            and not self.blink_verified
            for result in self.latest_liveness_results.values()
        )
        if self.recognition_service is None or (
            frame_index % self._recognition_interval() != 0 and not verify_blink
        ):
            return

        recognition_results = {}

        for face_index in confident_indices:
            face = faces[face_index]
            liveness_result = None

            if self.active_liveness_service is not None:
                liveness_result = self.latest_liveness_results.get(face_index)
                if (
                    liveness_result is None
                    or liveness_result.status not in self.TRACKED_LIVENESS_STATUSES
                ):
                    continue

            face_crop = self._face_for_recognition(frame_rgb, face, liveness_result)

            if face_crop is None:
                continue

            recognition_started = time.perf_counter()
            result = self.recognition_service.identify(face_crop)
            self.performance["recognition_ms"] = (
                time.perf_counter() - recognition_started
            ) * 1000.0
            stable_result = self.get_stable_identity(result)

            if (
                verify_blink
                and result["matched"]
                and result["person_id"] == self.session_person_id
            ):
                self.blink_verified = True

            if (
                stable_result["matched"]
                and self.session_person_id is not None
                and stable_result["person_id"] != self.session_person_id
            ):
                # Same track, different enrolled person (e.g. a photo held
                # in front of the face): drop the whole session.
                self.event_logger.log(
                    "recognition",
                    raw_person=result["person_id"],
                    similarity=round(result["similarity"], 4),
                    raw_matched=result["matched"],
                    stable_person=stable_result["person_id"],
                    stable_matched=True,
                    history=list(self.identity_history),
                    liveness=liveness_result.status if liveness_result else None,
                    published=False,
                    session_person=self.session_person_id,
                )
                self._invalidate_session(
                    "identity_changed",
                    "Phát hiện đổi người, thực hiện lại",
                    other_person=stable_result["person_id"],
                )
                return

            # With liveness, only a PASSED session publishes; the result is
            # matched only for the person locked when the challenge started.
            published = liveness_result is None or liveness_result.is_real

            self.event_logger.log(
                "recognition",
                raw_person=result["person_id"],
                similarity=round(result["similarity"], 4),
                raw_matched=result["matched"],
                stable_person=stable_result["person_id"],
                stable_matched=stable_result["matched"],
                history=list(self.identity_history),
                liveness=liveness_result.status if liveness_result is not None else None,
                published=published,
                session_person=self.session_person_id,
                face_conf=round(face.confidence, 3),
                face_box=[face.x, face.y, face.w, face.h],
                ms=round(self.performance["recognition_ms"], 1),
            )

            recognition_results[face_index] = stable_result

            if published and self.identity_state_service is not None:
                self.identity_state_service.update(
                    stable_result,
                    is_real=(
                        liveness_result.is_real if liveness_result is not None else None
                    ),
                    liveness_status=(
                        liveness_result.status if liveness_result is not None else None
                    ),
                    session_id=self.session_id,
                    track_id=self._liveness_epoch,
                    liveness_passed_at=self.session_passed_at,
                )

        self.latest_recognition_results = recognition_results

    def _run(self):
        previous_time = time.monotonic()
        frame_times = deque(maxlen=20)

        while not self.stop_event.is_set():
            try:
                frame_rgb = self.camera_service.capture_frame_rgb()
                self.analyze_frame(frame_rgb)

                current_time = time.monotonic()
                frame_times.append(current_time - previous_time)
                previous_time = current_time

                average_delta = sum(frame_times) / len(frame_times)
                fps = 1.0 / max(average_delta, 1e-6)
                self._log_perf(fps)

                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

                frame_bgr = self.annotate_frame(
                    frame_bgr,
                    self.latest_faces,
                    fps,
                    self.show_confidence,
                    self.latest_recognition_results,
                    self.latest_liveness_results,
                )

                success, jpeg = cv2.imencode(
                    ".jpg",
                    frame_bgr,
                    [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
                )

                if not success:
                    continue
                            
                jpeg_bytes = jpeg.tobytes()

                with self.condition:
                    self.latest_jpeg = jpeg_bytes
                    self.sequence += 1
                    self.last_error = None
                    self.condition.notify_all()

            except Exception as error:
                self.last_error = str(error)
                self.event_logger.log("error", message=str(error))
                self.alert_service.add("camera_error")
                logger.exception("Error in frame processing thread: %s", error)
                time.sleep(1)

    def health(self):
        return {
            "running": self.thread is not None and self.thread.is_alive(),
            "sequence": self.sequence,
            "last_error": self.last_error,
            "performance_ms": self.performance.copy(),
            "last_liveness": self.last_liveness,
        }
            
    def start(self):
        if self.thread is not None and self.thread.is_alive():
            return

        self.stop_event.clear()
        self.thread = threading.Thread(
            target=self._run,
            name="frame-processor",
            daemon=True,
        )
        self.thread.start()

    def stop(self):
        self.stop_event.set()

        with self.condition:
            self.condition.notify_all()

        if self.thread is not None:
            self.thread.join(timeout=3)

            if self.thread.is_alive():
                raise RuntimeError("Frame processor did not stop") 

        self.thread = None
    
    def wait_for_frame(self, last_sequence):
        with self.condition:
            self.condition.wait_for(
                lambda: self.sequence != last_sequence or self.stop_event.is_set(),
                timeout=2,
            )

            return self.sequence, self.latest_jpeg
