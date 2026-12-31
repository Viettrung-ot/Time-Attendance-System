"""Lightweight active blink challenge using OpenCV's eye cascade."""

from dataclasses import dataclass, field
import secrets
import threading
import time

import cv2

from services.eye_state_service import EyeStateTracker


@dataclass(frozen=True)
class ActiveLivenessResult:
    is_real: bool
    status: str
    instruction: str
    blink_count: int = 0
    blink_target: int = 0
    eyes_detected: int = 0
    # Incremented every time the challenge/session is reset (face lost,
    # second face, IoU jump, timeout, session cap, invalidate). Consumers
    # must drop anything bound to the previous epoch (e.g. identity votes).
    session_epoch: int = 0
    # Eye boxes of this frame, (x, y, w, h) as fractions of the face box.
    eye_boxes: tuple = ()
    # MediaPipe backend only: eye aspect ratio and the adaptive open baseline.
    ear: object = None
    ear_baseline: object = None
    # Eye-mouth ratio relative to open eyes: ~1 for a blink, lower when a
    # photo is tilted (EyeStateTracker).
    face_ratio: object = None
    # Landmarks of this frame for face alignment (EyeMeasurement.face_points).
    face_points: object = field(default=None, compare=False)
    # Why the last reset happened (no_face, multiple_faces, iou_jump,
    # challenge_timeout, session_cap, invalidated) and, for iou_jump, the
    # IoU between the previous and the current face box (Plan 8.4.5).
    reset_reason: object = None
    reset_iou: object = None
    # Challenge step after this frame: WAIT_OPEN, WAIT_CLOSE, WAIT_REOPEN, PASSED.
    phase: str = ""


class ActiveLivenessService:
    """Require a randomized eye-close/open sequence before face recognition."""

    FACE_IOU_RESET_THRESHOLD = 0.25
    OPEN_CONFIRM_FRAMES = 2
    CLOSED_CONFIRM_FRAMES = 2
    REOPEN_CONFIRM_FRAMES = 2
    CHALLENGE_TIMEOUT_SECONDS = 12.0
    EYE_REGION_WIDTH = 140
    # PASSED stays valid while the same single face track continues (any
    # face-count change or IoU jump resets the session in update()), up to
    # this hard cap measured from the moment the challenge was passed.
    DEFAULT_SESSION_MAX_SECONDS = 20.0

    MOVE_CLOSER_INSTRUCTION = "Lại gần camera hơn"

    def __init__(
        self,
        eye_cascade_path=None,
        session_max_seconds=None,
        blink_targets=(1, 2),
        min_face_width=0,
        eye_state_estimator=None,
        min_face_ratio=0.0,
        deep_closed_ratio=0.0,
    ):
        # None -> legacy Haar eye cascade; otherwise an object with
        # measure(frame_rgb, face) -> EyeMeasurement (MediaPipe EAR).
        self.eye_state_estimator = eye_state_estimator
        self._eye_tracker = EyeStateTracker(min_face_ratio)
        self._ear = None
        # > 0: every blink needs one closed frame with the EAR below this
        # fraction of the open baseline (fully closed eyes). A tilted photo
        # only narrows the eyes. MediaPipe backend only; 0 disables it.
        self.deep_closed_ratio = float(deep_closed_ratio)
        self._deep_closed = False
        self._face_points = None
        self.session_max_seconds = (
            self.DEFAULT_SESSION_MAX_SECONDS
            if session_max_seconds is None
            else float(session_max_seconds)
        )
        if self.session_max_seconds <= 0:
            raise ValueError("session_max_seconds must be > 0")

        self.blink_targets = tuple(int(target) for target in blink_targets)
        if not self.blink_targets or min(self.blink_targets) < 1:
            raise ValueError("blink_targets must contain integers >= 1")

        self.min_face_width = int(min_face_width)

        # The Haar eye cascade is only needed without an estimator.
        self.eye_cascade = None
        if eye_state_estimator is None:
            if eye_cascade_path is None:
                eye_cascade_path = (
                    cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
                )
            self.eye_cascade = cv2.CascadeClassifier(str(eye_cascade_path))
            if self.eye_cascade.empty():
                raise RuntimeError(f"Failed to load eye cascade: {eye_cascade_path}")

        self.lock = threading.Lock()
        self._last_box = None
        self._phase = "WAIT_OPEN"
        self._blink_target = 0
        self._blink_count = 0
        self._open_frames = 0
        self._closed_frames = 0
        self._phase_started_at = None
        self._passed_at = None
        self._status = "NO_FACE"
        self._instruction = "Đưa một khuôn mặt vào camera"
        self._eyes_detected = 0
        self._eye_boxes = ()
        self._epoch = 0
        self._reset_reason = None
        self._reset_iou = None

    def update(
        self,
        frame_rgb,
        face=None,
        face_count=0,
        can_start_challenge=True,
        waiting_instruction=None,
    ):
        """Update challenge state once per camera frame.

        ``can_start_challenge`` gates the WAITING -> CHALLENGE transition: the
        caller passes False until the face on this track has been recognized
        as an enrolled person, so a blink can never be bound to an identity
        that is established only afterwards. ``waiting_instruction`` is shown
        while the challenge is held back.
        """
        if face_count != 1 or face is None or not face.is_valid:
            with self.lock:
                self._reset_session("multiple_faces" if face_count > 1 else "no_face")
                if face_count > 1:
                    self._status = "MULTIPLE_FACES"
                    self._instruction = "Chỉ để một khuôn mặt trong khung hình"
                else:
                    self._status = "NO_FACE"
                    self._instruction = "Đưa một khuôn mặt vào camera"
                return self._result(False)

        # Expensive model/cascade work stays outside the lock.
        if self.eye_state_estimator is not None:
            measurement = self.eye_state_estimator.measure(frame_rgb, face)
            eyes_detected = None
        else:
            measurement = None
            eyes_detected = self._detect_open_eyes(frame_rgb, face)
        current_time = time.monotonic()

        with self.lock:
            if self._last_box is not None:
                iou = self._intersection_over_union(self._last_box, face)
                if iou < self.FACE_IOU_RESET_THRESHOLD:
                    self._reset_session("iou_jump", iou=iou)

            self._last_box = face

            # eye_state: True = open, False = closed, None = ambiguous (the
            # frame does not change any counter).
            if self.eye_state_estimator is not None:
                eye_state = self._eye_tracker.update(measurement)
                self._ear = measurement.ear if measurement is not None else None
                self._face_points = (
                    measurement.face_points if measurement is not None else None
                )
                # Keep eyes_detected meaningful for logs/dashboard:
                # 2 = open, 0 = closed, 1 = ambiguous.
                eyes_detected = {True: 2, False: 0, None: 1}[eye_state]
            else:
                eye_state = eyes_detected > 0
            self._eyes_detected = eyes_detected

            if self._phase == "PASSED":
                if self._passed_at is not None and (
                    current_time - self._passed_at <= self.session_max_seconds
                ):
                    self._status = "PASSED"
                    self._instruction = "Đã xác thực liveness"
                    return self._result(True)
                self._reset_challenge("session_cap")

            if self._phase_started_at is not None and (
                current_time - self._phase_started_at
                > self.CHALLENGE_TIMEOUT_SECONDS
            ):
                self._reset_challenge("challenge_timeout")

            if self._phase == "WAIT_OPEN":
                if eye_state is True:
                    self._open_frames += 1
                elif eye_state is False:
                    self._open_frames = 0

                face_close_enough = face.w >= self.min_face_width

                if (
                    self._open_frames >= self.OPEN_CONFIRM_FRAMES
                    and can_start_challenge
                    and face_close_enough
                ):
                    self._start_blink_challenge(current_time)
                else:
                    self._status = "WAITING"
                    if not can_start_challenge and waiting_instruction:
                        self._instruction = waiting_instruction
                    elif not face_close_enough:
                        self._instruction = self.MOVE_CLOSER_INSTRUCTION
                    else:
                        self._instruction = "Nhìn thẳng camera, mở mắt"

            elif self._phase == "WAIT_CLOSE":
                if eye_state is True:
                    self._closed_frames = 0
                    self._deep_closed = False
                elif eye_state is False:
                    self._closed_frames += 1
                    self._deep_closed |= self._is_deep_closed()

                if self._closed_frames >= self.CLOSED_CONFIRM_FRAMES:
                    self._phase = "WAIT_REOPEN"
                    self._open_frames = 0
                self._status = "CHALLENGE"
                self._instruction = self._blink_instruction()

            elif self._phase == "WAIT_REOPEN":
                if eye_state is True:
                    self._open_frames += 1
                elif eye_state is False:
                    self._open_frames = 0
                    self._deep_closed |= self._is_deep_closed()

                if self._open_frames >= self.REOPEN_CONFIRM_FRAMES:
                    if self._deep_closed:
                        self._blink_count += 1
                    # else: the eyes never closed fully, wait for a new blink.
                    self._deep_closed = False
                    self._closed_frames = 0
                    self._open_frames = 0
                    if self._blink_count >= self._blink_target:
                        self._phase = "PASSED"
                        self._passed_at = current_time
                        self._status = "PASSED"
                        self._instruction = "Đã xác thực liveness"
                        return self._result(True)
                    self._phase = "WAIT_CLOSE"

                self._status = "CHALLENGE"
                self._instruction = self._blink_instruction()

            return self._result(False)

    def invalidate(self, instruction="Thực hiện lại thử thách"):
        """Drop the current session (e.g. the identity changed on the track)."""
        with self.lock:
            self._reset_session("invalidated")
            self._status = "WAITING"
            self._instruction = instruction

    def snapshot(self):
        with self.lock:
            return {
                "status": self._status,
                "instruction": self._instruction,
                "blink_count": self._blink_count,
                "blink_target": self._blink_target,
                "eyes_detected": self._eyes_detected,
            }

    def _detect_open_eyes(self, frame_rgb, face):
        boxes = self._detect_eye_boxes(frame_rgb, face)
        self._eye_boxes = boxes
        return len(boxes)

    def _detect_eye_boxes(self, frame_rgb, face):
        """Eye boxes as (x, y, w, h) fractions of the face box width/height.

        The upper 65% of the face is resized to EYE_REGION_WIDTH pixels so
        the cascade cost (~29 ms on a Pi 4) and behaviour no longer depend on
        how close the person stands (measured: 35-67 ms for 150-230 px faces
        without normalization).
        """
        frame_height, frame_width = frame_rgb.shape[:2]
        x1 = max(0, face.x)
        y1 = max(0, face.y)
        x2 = min(frame_width, face.x + face.w)
        y2 = min(frame_height, face.y + face.h)

        if x2 <= x1 or y2 <= y1:
            return ()

        face_crop = frame_rgb[y1:y2, x1:x2]
        upper_face = face_crop[: max(1, int(face_crop.shape[0] * 0.65)), :]
        scale = self.EYE_REGION_WIDTH / upper_face.shape[1]
        resized = cv2.resize(
            upper_face,
            (self.EYE_REGION_WIDTH, max(1, int(round(upper_face.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )
        gray = cv2.equalizeHist(cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY))
        min_eye_size = max(6, int(self.EYE_REGION_WIDTH * 0.07))
        eyes = self.eye_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(min_eye_size, min_eye_size),
        )
        face_w = (x2 - x1) * scale
        face_h = (y2 - y1) * scale
        return tuple(
            (
                round(ex / face_w, 3),
                round(ey / face_h, 3),
                round(ew / face_w, 3),
                round(eh / face_h, 3),
            )
            for ex, ey, ew, eh in eyes
        )

    def _is_deep_closed(self):
        """True if this closed frame shows fully closed eyes."""
        if self.deep_closed_ratio <= 0 or self.eye_state_estimator is None:
            return True
        baseline = self._eye_tracker.baseline
        return (
            self._ear is not None
            and baseline is not None
            and self._ear < baseline * self.deep_closed_ratio
        )

    def _start_blink_challenge(self, current_time):
        self._phase = "WAIT_CLOSE"
        self._blink_target = secrets.choice(self.blink_targets)
        self._blink_count = 0
        self._closed_frames = 0
        self._deep_closed = False
        self._open_frames = 0
        self._phase_started_at = current_time
        self._status = "CHALLENGE"
        self._instruction = self._blink_instruction()

    def _blink_instruction(self):
        if self._blink_target == 2:
            return f"Nhắm mắt chậm (~1 giây) rồi mở {self._blink_target} lần ({self._blink_count}/{self._blink_target})"
        return f"Nhắm mắt chậm (~1 giây) rồi mở ({self._blink_count}/{self._blink_target})"

    def _reset_challenge(self, reason=None, iou=None):
        self._epoch += 1
        self._reset_reason = reason
        self._reset_iou = None if iou is None else round(iou, 3)
        self._phase = "WAIT_OPEN"
        self._blink_target = 0
        self._blink_count = 0
        self._open_frames = 0
        self._closed_frames = 0
        self._deep_closed = False
        self._phase_started_at = None
        self._passed_at = None
        self._status = "WAITING"
        self._instruction = "Nhìn thẳng camera, mở mắt"

    def _reset_session(self, reason=None, iou=None):
        self._last_box = None
        self._eyes_detected = 0
        self._eye_boxes = ()
        self._eye_tracker.reset()
        self._ear = None
        self._face_points = None
        self._reset_challenge(reason, iou)
        self._status = "NO_FACE"
        self._instruction = "Đưa một khuôn mặt vào camera"

    def _result(self, is_real):
        return ActiveLivenessResult(
            is_real=is_real,
            status=self._status,
            instruction=self._instruction,
            blink_count=self._blink_count,
            blink_target=self._blink_target,
            eyes_detected=self._eyes_detected,
            session_epoch=self._epoch,
            eye_boxes=self._eye_boxes,
            reset_reason=self._reset_reason,
            reset_iou=self._reset_iou,
            phase=self._phase,
            face_points=self._face_points,
            face_ratio=(
                None
                if self._eye_tracker.relative_face_ratio is None
                else round(self._eye_tracker.relative_face_ratio, 3)
            ),
            ear=None if self._ear is None else round(self._ear, 4),
            ear_baseline=(
                None
                if self._eye_tracker.baseline is None
                else round(self._eye_tracker.baseline, 4)
            ),
        )

    @staticmethod
    def _intersection_over_union(first, second):
        x1 = max(first.x, second.x)
        y1 = max(first.y, second.y)
        x2 = min(first.x + first.w, second.x + second.w)
        y2 = min(first.y + first.h, second.y + second.h)
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        union = first.w * first.h + second.w * second.h - intersection
        return intersection / union if union > 0 else 0.0
