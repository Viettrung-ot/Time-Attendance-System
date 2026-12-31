import json
import re
import time
import unittest
from unittest import mock

from services.active_liveness_service import ActiveLivenessService
from services.alert_service import ALERT_TYPES, ENROLL_ERRORS, AlertService
from services.face_types import FaceDetection

from test_api_log import DEVICE, SECRET, ApiLogTestCase, sign
from test_frame_processor import (
    MAIN_FACE,
    FakeEyes,
    FakeLiveness,
    FakeRecognizer,
    make_processor,
    run_frames,
)


def codes(service):
    """Alert codes, oldest first."""
    return [alert["code"] for alert in reversed(service.recent())]


class RecordingLogger:
    def __init__(self):
        self.events = []

    def log(self, event, **fields):
        self.events.append((event, fields))


class AlertServiceTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.logger = RecordingLogger()
        self.alerts = AlertService(self.logger, max_alerts=3, clock=lambda: self.now)

    def test_repeats_are_counted_in_one_entry(self):
        self.alerts.add("multiple_faces")
        self.now += 20
        self.alerts.add("multiple_faces")
        self.now += 20  # 20 s after the last repeat
        self.alerts.add("multiple_faces")
        self.assertEqual([a["count"] for a in self.alerts.recent()], [3])

        self.now += 31
        self.alerts.add("multiple_faces")
        self.assertEqual([a["count"] for a in self.alerts.recent()], [1, 3])
        self.assertEqual([a["id"] for a in self.alerts.recent()], [2, 1])

    def test_different_people_are_different_alerts(self):
        self.alerts.add("challenge_no_blink", person="trung")
        self.alerts.add("challenge_no_blink", person="duong")
        self.assertEqual(len(self.alerts.recent()), 2)

    def test_every_fingerprint_scan_is_a_separate_alert(self):
        self.alerts.add("fingerprint_no_match")
        self.alerts.add("fingerprint_no_match")
        self.assertEqual([a["count"] for a in self.alerts.recent()], [1, 1])

    def test_list_is_bounded_and_newest_first(self):
        for _ in range(5):
            self.alerts.add("fingerprint_no_match")
        self.assertEqual([a["id"] for a in self.alerts.recent()], [5, 4, 3])

    def test_unknown_code_and_missing_field_never_raise(self):
        self.alerts.add("attendance_recorded")
        self.alerts.add(None)
        self.assertEqual(self.alerts.recent(), [])
        self.alerts.add("face_mismatch")
        self.assertIn("?", self.alerts.recent()[0]["detail"])

    def test_alert_is_written_to_the_biometric_log(self):
        self.alerts.add("challenge_no_blink", person="trung")
        self.assertEqual(self.logger.events, [("alert", {
            "code": "challenge_no_blink", "level": "danger",
            "count": 1, "person": "trung",
        })])

    def test_texts_only_use_known_fields(self):
        for code, alert_type in ALERT_TYPES.items():
            with self.subTest(code=code):
                fields = set(re.findall(r"{(\w+)}", alert_type.detail))
                self.assertLessEqual(
                    fields, {"person", "other_person", "fingerprint_id", "reason"}
                )

    def test_lcd_texts_fit_the_16x2_display(self):
        for code, alert_type in ALERT_TYPES.items():
            for line in alert_type.lcd or ():
                with self.subTest(code=code, line=line):
                    self.assertTrue(line.isascii())
                    self.assertLessEqual(len(line), 16)

    def test_lcd_gets_the_newest_face_alert_and_a_new_key_per_repeat(self):
        self.assertEqual(self.alerts.latest_for_lcd(), {"key": None})
        self.alerts.add("challenge_no_blink", person="trung")
        self.now += 4
        self.alerts.add("fingerprint_no_match")  # the ESP32 shows this itself
        first = self.alerts.latest_for_lcd()
        self.assertEqual(
            (first["age"], first["level"], first["line1"], first["line2"]),
            (4.0, "danger", "! NGHI DUNG ANH", "Hay chop mat"),
        )
        self.assertNotIn("trung", str(first))

        self.alerts.add("challenge_no_blink", person="trung")
        repeat = self.alerts.latest_for_lcd()
        self.assertNotEqual(repeat["key"], first["key"])
        self.assertEqual(repeat["age"], 0.0)
        # A restarted service starts at id 1 again: the key must still differ.
        restarted = AlertService(clock=lambda: self.now)
        restarted.add("challenge_no_blink", person="trung")
        self.assertNotEqual(restarted.latest_for_lcd()["key"], first["key"])


class FaceAlertTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        patcher = mock.patch.object(time, "monotonic", lambda: self.now)
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_challenge(self):
        self.eyes = FakeEyes()
        self.recognizer = FakeRecognizer("trung")
        processor, _ = make_processor(
            [MAIN_FACE],
            self.recognizer,
            ActiveLivenessService(blink_targets=(1,), eye_state_estimator=self.eyes),
        )
        run_frames(processor, 10)
        self.assertEqual(processor.session_person_id, "trung")
        return processor

    def test_timeout_without_closed_eyes_is_a_suspected_photo(self):
        processor = self.make_challenge()
        self.now += 13
        run_frames(processor, 1)
        self.assertEqual(codes(processor.alert_service), ["challenge_no_blink"])
        alert = processor.alert_service.recent()[0]
        self.assertEqual(alert["level"], "danger")
        self.assertIn("trung", alert["detail"])

    def test_timeout_after_a_too_short_blink_is_only_a_warning(self):
        processor = self.make_challenge()
        self.eyes.ear = 0.10
        run_frames(processor, 1)
        self.eyes.ear = 0.30
        run_frames(processor, 2)
        self.now += 13
        run_frames(processor, 1)
        self.assertEqual(codes(processor.alert_service), ["challenge_incomplete"])

        # The earlier closed frame must not count for the next challenge.
        run_frames(processor, 10)
        self.assertEqual(processor.session_person_id, "trung")
        self.now += 13
        run_frames(processor, 1)
        self.assertEqual(
            codes(processor.alert_service),
            ["challenge_incomplete", "challenge_no_blink"],
        )

    def test_genuine_blink_raises_nothing(self):
        processor = self.make_challenge()
        self.eyes.ear = 0.10
        run_frames(processor, 2)
        self.eyes.ear = 0.30
        run_frames(processor, 4)
        self.now += 21  # session cap, then the person walks away
        run_frames(processor, 2)
        processor.detector_service.faces = []
        run_frames(processor, 5)
        self.assertEqual(codes(processor.alert_service), [])

    def test_blink_of_someone_else(self):
        processor = self.make_challenge()
        self.recognizer.person_id = "unknown"
        self.eyes.ear = 0.10
        run_frames(processor, 3)
        self.eyes.ear = 0.30
        run_frames(processor, 2)
        self.assertEqual(
            codes(processor.alert_service), ["blink_not_by_locked_person"]
        )
        self.assertIn("trung", processor.alert_service.recent()[0]["detail"])

    def test_person_changed_in_session(self):
        recognizer = FakeRecognizer("trung")
        processor, _ = make_processor([MAIN_FACE], recognizer, FakeLiveness("PASSED"))
        run_frames(processor, 8)
        recognizer.person_id = "duong"
        run_frames(processor, 6)
        self.assertEqual(codes(processor.alert_service), ["identity_changed"])
        detail = processor.alert_service.recent()[0]["detail"]
        self.assertIn("từ trung sang duong", detail)

    def test_unknown_face_is_reported_once_and_only_after_a_while(self):
        recognizer = FakeRecognizer("unknown", 0.4)
        processor, _ = make_processor([MAIN_FACE], recognizer, FakeLiveness())
        run_frames(processor, 10)
        self.now += 2.9
        run_frames(processor, 1)
        self.assertEqual(codes(processor.alert_service), [])
        self.now += 0.2
        run_frames(processor, 1)
        self.now += 60
        run_frames(processor, 5)
        self.assertEqual(codes(processor.alert_service), ["face_not_recognized"])

    def test_second_face_is_reported_only_when_it_stays(self):
        second = FaceDetection(400, 150, 110, 140, 0.85)
        processor, _ = make_processor(
            [MAIN_FACE, second], FakeRecognizer(), FakeLiveness()
        )
        run_frames(processor, 1)
        self.now += 0.5
        processor.detector_service.faces = [MAIN_FACE]
        run_frames(processor, 1)
        self.now += 5
        processor.detector_service.faces = [MAIN_FACE, second]
        run_frames(processor, 1)
        self.assertEqual(codes(processor.alert_service), [])
        self.now += 1.1
        run_frames(processor, 3)
        self.assertEqual(codes(processor.alert_service), ["multiple_faces"])


class FingerprintAlertTests(ApiLogTestCase):
    def alerts(self):
        response = self.client.get("/api/alerts/recent")
        self.assertEqual(response.status_code, 200)
        return response.get_json()["alerts"]

    def scan(self, fingerprint_id, event_id="evt-1", **kwargs):
        return self.post(
            {"event_id": event_id, "id": fingerprint_id, "confidence": 80}, **kwargs
        )

    def test_successful_scan_raises_nothing(self):
        self.live_face()
        self.assertEqual(self.scan(1).get_json()["status"], "attendance_recorded")
        self.assertEqual(self.alerts(), [])

    def test_buddy_punching(self):
        self.live_face("trung")
        self.scan(2)
        (alert,) = self.alerts()
        self.assertEqual((alert["code"], alert["level"]), ("face_mismatch", "danger"))
        self.assertIn("Vân tay của an nhưng trước camera là trung", alert["detail"])

    def test_failed_scans(self):
        self.scan(0, "evt-1")
        self.scan(9, "evt-2")
        self.scan(1, "evt-3")
        self.live_face(is_real=False)
        self.scan(1, "evt-4")
        self.assertEqual(
            [alert["code"] for alert in reversed(self.alerts())],
            ["fingerprint_no_match", "unknown_fingerprint_id",
             "face_not_ready", "liveness_not_passed"],
        )

    def test_idempotent_retry_is_not_a_second_alert(self):
        self.scan(0, "evt-1")
        response = self.scan(0, "evt-1")
        self.assertEqual(response.headers.get("X-Idempotent-Replay"), "true")
        self.assertEqual(len(self.alerts()), 1)

    def test_rejected_requests(self):
        self.scan(1, secret="c" * 64)
        self.scan(1, device="<script>")
        self.scan(1, timestamp=int(time.time()) - 60)
        self.scan(1, sequence=50)
        self.scan(1, sequence=50, event_id="evt-2")
        alerts = {alert["code"]: alert for alert in self.alerts()}
        self.assertEqual(alerts["request_forged"]["count"], 2)
        self.assertEqual(alerts["device_clock"]["level"], "warning")
        self.assertEqual(alerts["request_replayed"]["level"], "danger")
        self.assertNotIn("script", str(alerts))


class EnrollFailureTests(ApiLogTestCase):
    def report(self, body, sequence=1, secret=SECRET, path="/api/enroll-failed"):
        raw = json.dumps(body).encode()
        now = int(time.time())
        return self.client.post(path, data=raw, headers={
            "X-Device-ID": DEVICE,
            "X-Timestamp": str(now),
            "X-Sequence": str(sequence),
            "X-Boot-ID": self.boot_id,
            "X-Signature": sign(secret, DEVICE, now, sequence, self.boot_id, raw),
        })

    def body(self, error="mismatch", enroll_id=2):
        return {"type": "enroll_failed", "enroll_id": enroll_id, "error": error}

    def alerts(self):
        return self.client.get("/api/alerts/recent").get_json()["alerts"]

    def test_failure_is_shown_on_the_dashboard_only(self):
        self.assertEqual(self.report(self.body()).status_code, 200)
        (alert,) = self.alerts()
        self.assertEqual((alert["code"], alert["level"]), ("enroll_failed", "warning"))
        self.assertIn("ID 2: hai lần đặt ngón tay không khớp", alert["detail"])
        self.assertEqual(
            self.client.get("/api/alerts/lcd").get_json(), {"key": None}
        )
        self.assertEqual(self.count("fingerprint_events"), 0)

    def test_every_error_code_of_the_firmware_is_known(self):
        for sequence, error in enumerate(ENROLL_ERRORS, start=1):
            self.assertEqual(self.report(self.body(error), sequence).status_code, 200)
        self.assertEqual(len(self.alerts()), len(ENROLL_ERRORS))

    def test_scan_after_a_report_continues_the_same_sequence(self):
        self.report(self.body(), sequence=1)
        self.live_face()
        self.assertEqual(self.post(sequence=1).get_json()["reason"], "sequence_replay")
        self.assertEqual(
            self.post(sequence=2).get_json()["status"], "attendance_recorded"
        )

    def test_forged_and_replayed_reports_are_rejected(self):
        self.assertEqual(self.report(self.body(), secret="c" * 64).status_code, 401)
        self.assertEqual(self.report(self.body()).status_code, 200)
        self.assertEqual(self.report(self.body()).status_code, 401)
        self.assertEqual(
            [alert["code"] for alert in reversed(self.alerts())],
            ["request_forged", "enroll_failed", "request_replayed"],
        )

    def test_invalid_reports_and_endpoint_mixups_are_rejected(self):
        for body in (self.body("nope"), self.body(enroll_id=128),
                     self.body(enroll_id=True), {"enroll_id": 1}, []):
            with self.subTest(body=body):
                self.assertEqual(self.report(body).status_code, 400)
        self.assertEqual(self.report(self.body(), path="/api/log").status_code, 400)
        scan = {"event_id": "evt-1", "id": 1, "confidence": 80}
        self.assertEqual(self.report(scan).status_code, 400)
        self.assertEqual(self.alerts(), [])


# Imported only as base class: do not run its (empty) case here again.
del ApiLogTestCase


if __name__ == "__main__":
    unittest.main()
