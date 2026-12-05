import unittest
from unittest import mock

import numpy as np

from services import active_liveness_service as module
from services.active_liveness_service import ActiveLivenessService
from services.face_types import FaceDetection

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)
FACE = FaceDetection(200, 150, 120, 150, 0.9)


class ScriptedLiveness:
    """Drive ActiveLivenessService with scripted eye states and a fake clock."""

    def __init__(self, session_max_seconds=20.0):
        self.now = 1000.0
        self.eyes = 2
        self.service = ActiveLivenessService(session_max_seconds=session_max_seconds)
        self.service._detect_open_eyes = lambda frame, face: self.eyes

    def step(self, eyes_open, seconds=0.2, face=FACE, face_count=1):
        self.eyes = 2 if eyes_open else 0
        self.now += seconds
        with mock.patch.object(module.time, "monotonic", return_value=self.now):
            return self.service.update(FRAME, face, face_count=face_count)

    def pass_challenge(self):
        result = None
        for _ in range(2):
            result = self.step(True)
        for _ in range(self.service._blink_target):
            for _ in range(2):
                self.step(False)
            for _ in range(2):
                result = self.step(True)
        return result


class ActiveLivenessSessionTests(unittest.TestCase):
    def test_blink_sequence_passes(self):
        driver = ScriptedLiveness()
        result = driver.pass_challenge()
        self.assertTrue(result.is_real)
        self.assertEqual(result.status, "PASSED")

    def test_passed_survives_beyond_three_seconds_on_same_track(self):
        driver = ScriptedLiveness(session_max_seconds=20.0)
        driver.pass_challenge()

        result = None
        for _ in range(50):  # 10 seconds
            result = driver.step(True)
        self.assertEqual(result.status, "PASSED")

    def test_passed_expires_after_session_max(self):
        driver = ScriptedLiveness(session_max_seconds=5.0)
        driver.pass_challenge()

        result = driver.step(True, seconds=5.5)
        self.assertFalse(result.is_real)
        self.assertNotEqual(result.status, "PASSED")

    def test_face_loss_and_second_face_reset_the_session(self):
        for face_count in (0, 2):
            driver = ScriptedLiveness()
            driver.pass_challenge()
            result = driver.step(True, face=None if face_count == 0 else FACE,
                                 face_count=face_count)
            self.assertFalse(result.is_real)
            result = driver.step(True)
            self.assertNotEqual(result.status, "PASSED")

    def test_box_jump_resets_the_session(self):
        driver = ScriptedLiveness()
        driver.pass_challenge()
        moved = FaceDetection(450, 150, 120, 150, 0.9)
        result = driver.step(True, face=moved)
        self.assertNotEqual(result.status, "PASSED")

    def test_reset_reason_is_reported(self):
        """Plan 8.4.5: every session reset says why (and the IoU of a jump)."""
        driver = ScriptedLiveness(session_max_seconds=5.0)
        self.assertIsNone(driver.step(True).reset_reason)

        driver.pass_challenge()
        moved = FaceDetection(450, 150, 120, 150, 0.9)
        result = driver.step(True, face=moved)
        self.assertEqual(result.reset_reason, "iou_jump")
        self.assertEqual(result.reset_iou, 0.0)

        driver.pass_challenge()
        self.assertEqual(driver.step(True, seconds=5.5).reset_reason, "session_cap")

        self.assertEqual(driver.step(True, face=None, face_count=0).reset_reason, "no_face")
        self.assertEqual(driver.step(True, face_count=2).reset_reason, "multiple_faces")

        driver.step(True)
        driver.step(True)
        driver.step(True)  # challenge starts
        self.assertEqual(driver.step(True, seconds=13).reset_reason, "challenge_timeout")

        driver.service.invalidate("again")
        self.assertEqual(driver.step(True).reset_reason, "invalidated")

    def test_invalidate_drops_passed_session(self):
        driver = ScriptedLiveness()
        driver.pass_challenge()
        driver.service.invalidate("again")
        self.assertEqual(driver.service.snapshot()["status"], "WAITING")
        result = driver.step(True)
        self.assertNotEqual(result.status, "PASSED")

    def test_challenge_is_held_back_until_identity_is_ready(self):
        driver = ScriptedLiveness()
        for _ in range(5):
            driver.eyes = 2
            driver.now += 0.2
            with mock.patch.object(module.time, "monotonic", return_value=driver.now):
                result = driver.service.update(
                    FRAME, FACE, face_count=1,
                    can_start_challenge=False,
                    waiting_instruction="Đang nhận diện",
                )
        self.assertEqual(result.status, "WAITING")
        self.assertEqual(result.instruction, "Đang nhận diện")

        result = driver.step(True)  # identity ready, eyes already open
        self.assertEqual(result.status, "CHALLENGE")

    def test_epoch_changes_on_every_reset(self):
        driver = ScriptedLiveness()
        first = driver.step(True).session_epoch
        driver.service.invalidate()
        self.assertGreater(driver.step(True).session_epoch, first)

        before = driver.step(True).session_epoch
        driver.step(True, face=None, face_count=0)
        self.assertGreater(driver.step(True).session_epoch, before)

    def test_single_blink_target(self):
        driver = ScriptedLiveness()
        driver.service.blink_targets = (1,)
        for _ in range(2):
            result = driver.step(True)
        self.assertEqual(result.status, "CHALLENGE")
        self.assertEqual(result.blink_target, 1)

    def test_small_face_must_move_closer_before_challenge(self):
        driver = ScriptedLiveness()
        driver.service.min_face_width = 140
        small = FaceDetection(250, 200, 90, 110, 0.9)
        for _ in range(5):
            result = driver.step(True, face=small)
        self.assertEqual(result.status, "WAITING")
        self.assertEqual(result.instruction, ActiveLivenessService.MOVE_CLOSER_INSTRUCTION)

        close = FaceDetection(230, 180, 150, 180, 0.9)  # IoU with small > 0.25
        result = driver.step(True, face=close)
        self.assertEqual(result.status, "CHALLENGE")

    def test_invalid_blink_targets_are_rejected(self):
        for targets in ((), (0,), (1, -1)):
            with self.assertRaises(ValueError):
                ActiveLivenessService(blink_targets=targets)

    def test_invalid_session_max_is_rejected(self):
        with self.assertRaises(ValueError):
            ActiveLivenessService(session_max_seconds=0)


if __name__ == "__main__":
    unittest.main()
