import unittest
from collections import deque

import numpy as np

from services.active_liveness_service import ActiveLivenessResult, ActiveLivenessService
from services.eye_state_service import EyeMeasurement
from services.face_types import FaceDetection
from services.frame_processor_service import FrameProcessorService
from services.identity_state_service import IdentityStateService

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
MAIN_FACE = FaceDetection(200, 150, 120, 150, 0.86)
BACKGROUND_FACE = FaceDetection(57, 244, 85, 110, 0.58)


class FakeDetector:
    enabled = True

    def __init__(self, faces):
        self.faces = faces

    def detect(self, frame_rgb):
        return list(self.faces)


class FakeRecognizer:
    def __init__(self, person_id="trung", similarity=0.9):
        self.person_id = person_id
        self.similarity = similarity
        self.calls = 0

    def identify(self, face_rgb):
        self.calls += 1
        return {
            "person_id": self.person_id,
            "similarity": self.similarity,
            "matched": self.person_id != "unknown",
        }


class FakeEyes:
    """Eye estimator with a scripted eye aspect ratio (0.30 open, 0.10 closed)."""

    ear = 0.30

    def measure(self, frame_rgb, face):
        return EyeMeasurement(self.ear, self.ear, self.ear, 0.99)


class FakeLiveness:
    """Scripted liveness that honours the can_start_challenge gate.

    ``want`` is the status the user would reach (WAITING / CHALLENGE /
    PASSED). With ignore_gate=True it simulates a broken liveness service
    that starts the challenge regardless of the gate.
    """

    def __init__(self, want="CHALLENGE", ignore_gate=False):
        self.want = want
        self.ignore_gate = ignore_gate
        self.started = False
        self.epoch = 0
        self.update_calls = []
        self.invalidated = False

    def update(self, frame_rgb, face=None, face_count=0,
               can_start_challenge=True, waiting_instruction=None):
        self.update_calls.append((face, face_count, can_start_challenge))
        if face_count != 1:
            self.reset()
            status = "MULTIPLE_FACES" if face_count > 1 else "NO_FACE"
        elif self.want == "WAITING":
            status = "WAITING"
        elif self.started or can_start_challenge or self.ignore_gate:
            # Like the real service: the challenge always runs (here one
            # closed-eye frame) before PASSED.
            status = self.want if self.started else "CHALLENGE"
            self.started = True
        else:
            status = "WAITING"
        return ActiveLivenessResult(
            is_real=status == "PASSED",
            status=status,
            instruction=waiting_instruction or "",
            session_epoch=self.epoch,
        )

    def reset(self):
        """Simulate a challenge timeout / session cap / track reset."""
        self.epoch += 1
        self.started = False

    def snapshot(self):
        return {}

    def invalidate(self, instruction=""):
        self.invalidated = True
        self.reset()


def make_processor(faces, recognizer, liveness):
    identity = IdentityStateService()
    processor = FrameProcessorService(
        camera_service=None,
        detector_service=FakeDetector(faces),
        jpeg_quality=80,
        detector_every_n_frames=1,
        show_confidence=True,
        recognition_service=recognizer,
        min_face_confidence_for_recognition=0.70,
        identity_state_service=identity,
        active_liveness_service=liveness,
    )
    return processor, identity


def run_frames(processor, count):
    for _ in range(count):
        processor.analyze_frame(FRAME)


def last_status(processor):
    results = list(processor.latest_liveness_results.values())
    return results[0].status if results else None


class RecognizeFirstTests(unittest.TestCase):
    def test_challenge_starts_only_after_identity_is_stable(self):
        liveness = FakeLiveness("CHALLENGE")
        processor, identity = make_processor([MAIN_FACE], FakeRecognizer(), liveness)

        run_frames(processor, 5)  # recognitions on frames 0, 2, 4 -> 3 votes
        self.assertEqual(last_status(processor), "WAITING")
        self.assertFalse(any(call[2] for call in liveness.update_calls))

        run_frames(processor, 1)
        self.assertEqual(last_status(processor), "CHALLENGE")
        self.assertEqual(processor.session_person_id, "trung")
        self.assertFalse(identity.get_current()["matched"])  # not live yet

    def test_unknown_face_never_gets_a_challenge(self):
        liveness = FakeLiveness("CHALLENGE")
        processor, identity = make_processor(
            [MAIN_FACE], FakeRecognizer("unknown", 0.4), liveness
        )
        run_frames(processor, 20)

        self.assertEqual(last_status(processor), "WAITING")
        self.assertIsNone(processor.session_person_id)
        self.assertFalse(identity.get_current()["matched"])

    def test_match_is_published_on_first_recognition_after_passed(self):
        liveness = FakeLiveness("CHALLENGE")
        processor, identity = make_processor([MAIN_FACE], FakeRecognizer(), liveness)
        run_frames(processor, 6)

        liveness.want = "PASSED"
        run_frames(processor, 1)  # frame 6 -> recognition

        current = identity.get_current()
        self.assertTrue(current["matched"])
        self.assertEqual(current["person_id"], "trung")

        snapshot = identity.get_attendance_snapshot(3)
        self.assertTrue(snapshot.is_valid)
        self.assertEqual(snapshot.session_id, processor.session_id)
        self.assertIsNotNone(snapshot.liveness_passed_at)

    def test_snapshot_is_invalid_during_challenge(self):
        liveness = FakeLiveness("CHALLENGE")
        processor, identity = make_processor([MAIN_FACE], FakeRecognizer(), liveness)
        run_frames(processor, 8)

        snapshot = identity.get_attendance_snapshot(3)
        self.assertFalse(snapshot.is_valid)
        self.assertEqual(snapshot.rejection_reason, "liveness_not_passed")


class RejectionReasonTests(unittest.TestCase):
    """The snapshot reason drives the ESP32 LCD text, so it must match reality.

    Regression (log 2026-11-30): with nobody in front of the camera the
    reason was overwritten with liveness_not_passed ("Chop mat truoc")
    instead of face_not_ready ("Nhin vao camera").
    """

    def reason(self, identity):
        return identity.get_attendance_snapshot(3).rejection_reason

    def test_no_face_reports_face_not_ready(self):
        processor, identity = make_processor([], FakeRecognizer(), FakeLiveness())
        run_frames(processor, 3)
        self.assertEqual(self.reason(identity), "face_not_ready")

    def test_face_leaving_reports_face_not_ready(self):
        processor, identity = make_processor(
            [MAIN_FACE], FakeRecognizer(), FakeLiveness("CHALLENGE")
        )
        run_frames(processor, 8)
        self.assertEqual(self.reason(identity), "liveness_not_passed")

        processor.detector_service.faces = []
        run_frames(processor, 2)
        self.assertEqual(self.reason(identity), "face_not_ready")

    def test_two_faces_report_face_not_ready(self):
        second = FaceDetection(400, 150, 110, 140, 0.85)
        processor, identity = make_processor(
            [MAIN_FACE, second], FakeRecognizer(), FakeLiveness("PASSED")
        )
        run_frames(processor, 3)
        self.assertEqual(self.reason(identity), "face_not_ready")

    def test_face_waiting_for_challenge_reports_liveness_not_passed(self):
        processor, identity = make_processor(
            [MAIN_FACE], FakeRecognizer(), FakeLiveness("WAITING")
        )
        run_frames(processor, 6)
        self.assertEqual(self.reason(identity), "liveness_not_passed")


class SessionAttackTests(unittest.TestCase):
    def test_blink_by_unknown_then_photo_is_never_published(self):
        """Stranger passes the blink, then shows an enrolled person's photo."""
        liveness = FakeLiveness("PASSED", ignore_gate=True)
        recognizer = FakeRecognizer("unknown", 0.4)
        processor, identity = make_processor([MAIN_FACE], recognizer, liveness)

        run_frames(processor, 1)  # broken liveness says PASSED with no identity
        self.assertTrue(liveness.invalidated)
        self.assertIsNone(processor.session_person_id)

        liveness.ignore_gate = False  # real service: gate is honoured
        liveness.want = "CHALLENGE"  # a photo cannot blink
        recognizer.person_id = "trung"  # photo held up
        run_frames(processor, 10)

        # The photo is recognized, the challenge may start, but it can only
        # pass with a real blink; no identity is published before that.
        self.assertFalse(identity.get_current()["matched"])

    def make_real_liveness_processor(self):
        """Real ActiveLivenessService driven by a scripted eye aspect ratio."""
        eyes = FakeEyes()
        recognizer = FakeRecognizer("trung")
        processor, identity = make_processor(
            [MAIN_FACE],
            recognizer,
            ActiveLivenessService(blink_targets=(1,), eye_state_estimator=eyes),
        )
        run_frames(processor, 10)
        self.assertEqual(last_status(processor), "CHALLENGE")
        self.assertEqual(processor.session_person_id, "trung")
        return processor, identity, recognizer, eyes

    def test_blink_of_locked_person_passes_on_any_frame_parity(self):
        for extra_frames in (0, 1):  # recognition runs on every 2nd frame
            with self.subTest(extra_frames=extra_frames):
                processor, identity, _, eyes = self.make_real_liveness_processor()
                run_frames(processor, extra_frames)
                eyes.ear = 0.10
                run_frames(processor, 2)
                eyes.ear = 0.30
                run_frames(processor, 4)
                self.assertEqual(last_status(processor), "PASSED")
                self.assertTrue(identity.get_attendance_snapshot(3).is_valid)

    def test_photo_then_stranger_blink_then_photo_is_rejected(self):
        """Photo locks the identity, a stranger blinks at the same place."""
        for extra_frames in (0, 1):
            with self.subTest(extra_frames=extra_frames):
                processor, identity, recognizer, eyes = self.make_real_liveness_processor()
                run_frames(processor, extra_frames)
                recognizer.person_id = "unknown"
                eyes.ear = 0.10
                run_frames(processor, 3)
                eyes.ear = 0.30
                run_frames(processor, 1)
                recognizer.person_id = "trung"  # photo back as early as possible
                for _ in range(20):
                    run_frames(processor, 1)
                    self.assertFalse(identity.get_attendance_snapshot(3).is_valid)

    def test_single_closed_frame_of_photo_does_not_vouch_for_stranger(self):
        """One noisy closed frame on the photo must not verify a later blink."""
        processor, identity, recognizer, eyes = self.make_real_liveness_processor()
        eyes.ear = 0.10
        run_frames(processor, 1)
        eyes.ear = 0.30
        run_frames(processor, 2)
        recognizer.person_id = "unknown"
        eyes.ear = 0.10
        run_frames(processor, 3)
        eyes.ear = 0.30
        run_frames(processor, 1)
        recognizer.person_id = "trung"
        for _ in range(20):
            run_frames(processor, 1)
            self.assertFalse(identity.get_attendance_snapshot(3).is_valid)

    def test_identity_change_in_session_invalidates_liveness(self):
        liveness = FakeLiveness("PASSED")
        recognizer = FakeRecognizer("trung")
        processor, identity = make_processor([MAIN_FACE], recognizer, liveness)
        run_frames(processor, 8)
        self.assertEqual(processor.session_person_id, "trung")
        self.assertTrue(identity.get_current()["matched"])

        recognizer.person_id = "an"
        run_frames(processor, 6)  # "an" reaches 3 votes on the third call

        self.assertTrue(liveness.invalidated)
        self.assertIsNone(processor.session_person_id)
        self.assertFalse(identity.get_current()["matched"])

    def test_session_reset_clears_vote_and_identity(self):
        liveness = FakeLiveness("PASSED")
        processor, identity = make_processor([MAIN_FACE], FakeRecognizer(), liveness)
        run_frames(processor, 8)
        self.assertTrue(identity.get_current()["matched"])

        liveness.reset()  # e.g. session cap reached
        liveness.want = "WAITING"
        run_frames(processor, 1)  # frame 8: reset, then one fresh vote

        self.assertEqual(list(processor.identity_history), ["trung"])
        self.assertIsNone(processor.session_person_id)
        self.assertFalse(identity.get_current()["matched"])


class SingleFaceRuleTests(unittest.TestCase):
    def test_low_confidence_background_face_is_not_a_second_face(self):
        liveness = FakeLiveness("CHALLENGE")
        processor, _ = make_processor(
            [MAIN_FACE, BACKGROUND_FACE], FakeRecognizer(), liveness
        )
        run_frames(processor, 1)

        face, face_count, _ = liveness.update_calls[-1]
        self.assertEqual(face_count, 1)
        self.assertEqual(face, MAIN_FACE)
        self.assertEqual(list(processor.latest_liveness_results), [0])

    def test_two_confident_faces_are_rejected(self):
        second = FaceDetection(400, 150, 110, 140, 0.85)
        liveness = FakeLiveness("PASSED")
        recognizer = FakeRecognizer()
        processor, identity = make_processor([MAIN_FACE, second], recognizer, liveness)
        run_frames(processor, 4)

        self.assertEqual(liveness.update_calls[-1][1], 2)
        self.assertEqual(recognizer.calls, 0)
        self.assertFalse(identity.get_current()["matched"])


class StableIdentityTests(unittest.TestCase):
    def test_raw_match_does_not_leak_when_majority_is_unknown(self):
        processor, _ = make_processor([], None, None)
        processor.identity_history = deque(["unknown", "unknown"], maxlen=5)

        result = processor.get_stable_identity(
            {"person_id": "trung", "similarity": 0.7, "matched": True}
        )

        self.assertFalse(result["matched"])
        self.assertEqual(result["person_id"], "unknown")
        self.assertEqual(result["similarity"], 0.7)

    def test_vote_state(self):
        processor, _ = make_processor([], None, None)
        self.assertEqual(processor.vote_state(), ("unknown", False))
        processor.identity_history.extend(["trung", "unknown", "trung", "trung"])
        self.assertEqual(processor.vote_state(), ("trung", True))


if __name__ == "__main__":
    unittest.main()
