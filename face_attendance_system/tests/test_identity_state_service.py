import threading
import unittest
from dataclasses import FrozenInstanceError
from unittest import mock

from services import identity_state_service as module
from services.identity_state_service import (
    REASON_FACE_NOT_READY,
    REASON_FACE_STALE,
    REASON_FACE_UNKNOWN,
    REASON_LIVENESS_NOT_PASSED,
    IdentityStateService,
)

MATCH = {"person_id": "trung", "similarity": 0.91, "matched": True}
UNKNOWN = {"person_id": "unknown", "similarity": 0.4, "matched": False}


def publish(service, result=MATCH, is_real=True, at=1000.0):
    with mock.patch.object(module.time, "time", return_value=at):
        service.update(
            result,
            is_real=is_real,
            liveness_status="PASSED" if is_real else "CHALLENGE",
            session_id="s1",
            track_id=7,
            liveness_passed_at=at - 1,
        )


class IdentityStateServiceTests(unittest.TestCase):
    def test_reset_clears_identity_and_recency(self):
        service = IdentityStateService()
        publish(service)
        service.reset()

        current = service.get_current()
        self.assertEqual(current["person_id"], "unknown")
        self.assertFalse(current["matched"])
        self.assertIsNone(current["updated_at"])
        self.assertFalse(service.get_attendance_snapshot(10).is_valid)

    def test_valid_snapshot_for_live_matched_face(self):
        service = IdentityStateService()
        publish(service, at=1000.0)
        snapshot = service.get_attendance_snapshot(3, now=1001.0)

        self.assertTrue(snapshot.is_valid)
        self.assertIsNone(snapshot.rejection_reason)
        self.assertEqual(
            (snapshot.person_id, snapshot.session_id, snapshot.track_id),
            ("trung", "s1", 7),
        )
        self.assertEqual(snapshot.liveness_status, "PASSED")

    def test_snapshot_is_immutable(self):
        snapshot = IdentityStateService().get_attendance_snapshot(3)
        with self.assertRaises(FrozenInstanceError):
            snapshot.person_id = "trung"

    def test_face_lost_gives_not_ready(self):
        service = IdentityStateService()
        publish(service)
        service.reset(REASON_FACE_NOT_READY)
        snapshot = service.get_attendance_snapshot(3, now=1000.5)
        self.assertFalse(snapshot.is_valid)
        self.assertEqual(snapshot.rejection_reason, REASON_FACE_NOT_READY)

    def test_stale_identity_is_rejected(self):
        service = IdentityStateService()
        publish(service, at=1000.0)
        snapshot = service.get_attendance_snapshot(3, now=1003.5)
        self.assertEqual(snapshot.rejection_reason, REASON_FACE_STALE)

    def test_not_live_is_rejected(self):
        service = IdentityStateService()
        publish(service, is_real=False)
        snapshot = service.get_attendance_snapshot(3, now=1000.5)
        self.assertEqual(snapshot.rejection_reason, REASON_LIVENESS_NOT_PASSED)

        service.reset(REASON_LIVENESS_NOT_PASSED)
        snapshot = service.get_attendance_snapshot(3, now=1000.5)
        self.assertEqual(snapshot.rejection_reason, REASON_LIVENESS_NOT_PASSED)

    def test_liveness_disabled_is_fail_closed(self):
        service = IdentityStateService(require_liveness=True)
        publish(service, is_real=None)
        snapshot = service.get_attendance_snapshot(3, now=1000.5)
        self.assertEqual(snapshot.rejection_reason, REASON_LIVENESS_NOT_PASSED)

    def test_unknown_face_is_rejected(self):
        service = IdentityStateService()
        publish(service, result=UNKNOWN)
        snapshot = service.get_attendance_snapshot(3, now=1000.5)
        self.assertEqual(snapshot.rejection_reason, REASON_FACE_UNKNOWN)

    def test_snapshot_is_consistent_under_concurrent_updates(self):
        service = IdentityStateService()
        stop = threading.Event()

        def writer():
            while not stop.is_set():
                service.update(MATCH, is_real=True, session_id="a", liveness_status="PASSED")
                service.update(UNKNOWN, is_real=False, session_id="b", liveness_status="CHALLENGE")

        thread = threading.Thread(target=writer)
        thread.start()
        try:
            for _ in range(2000):
                snapshot = service.get_attendance_snapshot(3)
                if snapshot.session_id == "a":
                    self.assertEqual((snapshot.person_id, snapshot.is_real), ("trung", True))
                elif snapshot.session_id == "b":
                    self.assertEqual((snapshot.person_id, snapshot.is_real), ("unknown", False))
        finally:
            stop.set()
            thread.join()


if __name__ == "__main__":
    unittest.main()
