"""Current face identity + liveness, shared between the frame thread and
the HTTP threads (Plan section 3).

The frame processor publishes the stable identity of the current liveness
session; /api/log reads an immutable IdentitySessionSnapshot taken inside the
lock, so the 2FA decision never sees a half-updated state.
"""

from dataclasses import dataclass
import threading
import time
from typing import Optional

# Coarse rejection reasons exposed in snapshots.
REASON_FACE_NOT_READY = "face_not_ready"        # no face / session reset
REASON_FACE_STALE = "face_stale"                # not confirmed recently
REASON_LIVENESS_NOT_PASSED = "liveness_not_passed"
REASON_FACE_UNKNOWN = "face_unknown"


@dataclass(frozen=True)
class IdentitySessionSnapshot:
    is_valid: bool
    session_id: Optional[str]
    track_id: Optional[int]
    person_id: str
    similarity: float
    is_real: bool
    liveness_status: Optional[str]
    liveness_passed_at: Optional[float]
    captured_at: Optional[float]
    rejection_reason: Optional[str] = None


class IdentityStateService:
    def __init__(self, require_liveness=True):
        self.require_liveness = require_liveness
        self.lock = threading.Lock()
        self._clear(REASON_FACE_NOT_READY)

    def _clear(self, reason):
        self.person_id = "unknown"
        self.similarity = 0.0
        self.matched = False
        self.updated_at = None
        self.is_real = False
        self.liveness_status = None
        self.liveness_passed_at = None
        self.session_id = None
        self.track_id = None
        self.reset_reason = reason

    def update(
        self,
        recognition_result,
        is_real=None,
        liveness_status=None,
        session_id=None,
        track_id=None,
        liveness_passed_at=None,
    ):
        """Publish the stable identity of the current session.

        is_real=None means liveness is not running (counts as not live).
        """
        if recognition_result is None:
            return

        with self.lock:
            self.person_id = recognition_result["person_id"]
            self.similarity = float(recognition_result["similarity"])
            self.matched = bool(recognition_result["matched"])
            self.updated_at = time.time()
            self.is_real = bool(is_real)
            self.liveness_status = liveness_status
            self.liveness_passed_at = liveness_passed_at
            self.session_id = session_id
            self.track_id = track_id
            self.reset_reason = None

    def reset(self, reason=REASON_FACE_NOT_READY):
        """Clear the current face identity so it cannot be reused."""
        with self.lock:
            self._clear(reason)

    def get_current(self):
        with self.lock:
            return {
                "person_id": self.person_id,
                "similarity": self.similarity,
                "matched": self.matched,
                "updated_at": self.updated_at,
                "liveness_status": self.liveness_status,
                "session_id": self.session_id,
            }

    def is_recent(self, max_age_seconds):
        with self.lock:
            if self.updated_at is None:
                return False

            return time.time() - self.updated_at <= max_age_seconds

    def get_attendance_snapshot(self, max_age_seconds, now=None):
        """Immutable snapshot for the 2FA decision, taken inside the lock."""
        now = time.time() if now is None else now

        with self.lock:
            if self.updated_at is None:
                reason = self.reset_reason or REASON_FACE_NOT_READY
            elif now - self.updated_at > max_age_seconds:
                reason = REASON_FACE_STALE
            elif self.require_liveness and not self.is_real:
                reason = REASON_LIVENESS_NOT_PASSED
            elif not self.matched or self.person_id == "unknown":
                reason = REASON_FACE_UNKNOWN
            else:
                reason = None

            return IdentitySessionSnapshot(
                is_valid=reason is None,
                session_id=self.session_id,
                track_id=self.track_id,
                person_id=self.person_id,
                similarity=self.similarity,
                is_real=self.is_real,
                liveness_status=self.liveness_status,
                liveness_passed_at=self.liveness_passed_at,
                captured_at=self.updated_at,
                rejection_reason=reason,
            )
