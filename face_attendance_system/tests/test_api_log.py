import json
import sqlite3
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path

from flask import Flask

from routes.stream_routes import register_routes
from services.attendance_service import AttendanceService
from services.device_auth_service import load_device_registry, sign
from services.identity_state_service import (
    REASON_FACE_NOT_READY,
    REASON_LIVENESS_NOT_PASSED,
    IdentityStateService,
)

DEVICE = "esp32-as608-01"
SECRET = "a" * 64
OLD_SECRET = "b" * 64


class FakeFrameProcessor:
    def health(self):
        return {"running": True, "last_error": None, "last_liveness": None}


class ApiLogTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "attendance.sqlite3"
        self.attendance = AttendanceService(self.db_path, {1: "trung", 2: "an"})
        self.identity = IdentityStateService(require_liveness=True)
        self.registry = {
            DEVICE: {"active_secret": SECRET, "previous_secret": OLD_SECRET, "status": "active"}
        }
        self.app = self.make_app(self.registry)
        self.client = self.app.test_client()
        self.boot_id = str(uuid.uuid4())
        self.sequence = 0

    def tearDown(self):
        self.tmp.cleanup()

    def make_app(self, registry):
        app = Flask(__name__)
        register_routes(
            app,
            FakeFrameProcessor(),
            self.attendance,
            self.identity,
            device_registry=registry,
        )
        return app

    # -- helpers ---------------------------------------------------------
    def live_face(self, person="trung", is_real=True):
        self.identity.update(
            {"person_id": person, "similarity": 0.9, "matched": person != "unknown"},
            is_real=is_real,
            liveness_status="PASSED" if is_real else "CHALLENGE",
            session_id="session-1",
            track_id=1,
            liveness_passed_at=time.time(),
        )

    def post(self, body=None, sequence=None, boot_id=None, secret=SECRET,
             device=DEVICE, timestamp=None, tamper=None, client=None):
        if sequence is None:
            self.sequence += 1
            sequence = self.sequence
        boot_id = boot_id or self.boot_id
        timestamp = int(time.time()) if timestamp is None else timestamp
        body = body or {"event_id": f"evt-{uuid.uuid4().hex[:12]}", "id": 1, "confidence": 80}
        raw = json.dumps(body).encode()
        headers = {
            "Content-Type": "application/json",
            "X-Device-ID": device,
            "X-Timestamp": str(timestamp),
            "X-Sequence": str(sequence),
            "X-Boot-ID": boot_id,
            "X-Signature": sign(secret, device, timestamp, sequence, boot_id, raw),
        }
        if tamper is not None:
            raw = tamper(raw)
        return (client or self.client).post("/api/log", data=raw, headers=headers)

    def count(self, table):
        with sqlite3.connect(self.db_path) as connection:
            return connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


class AuthenticationTests(ApiLogTestCase):
    def test_valid_request_records_attendance(self):
        self.live_face()
        response = self.post()
        self.assertEqual(response.status_code, 200, response.get_json())
        body = response.get_json()
        self.assertEqual(body["status"], "attendance_recorded")
        self.assertTrue(body["matched"])
        self.assertEqual(body["name"], "trung")
        self.assertEqual(self.count("attendance_records"), 1)

    def test_wrong_secret_is_rejected(self):
        response = self.post(secret="c" * 64)
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.get_json()["reason"], "bad_signature")
        self.assertEqual(self.count("fingerprint_events"), 0)

    def test_previous_secret_is_accepted_for_key_rotation(self):
        self.live_face()
        self.assertEqual(self.post(secret=OLD_SECRET).status_code, 200)

    def test_unknown_device_is_rejected(self):
        response = self.post(device="esp32-unknown")
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.get_json()["reason"], "unknown_device")

    def test_timestamp_drift_is_rejected(self):
        response = self.post(timestamp=int(time.time()) - 31)
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.get_json()["reason"], "timestamp_out_of_window")

    def test_tampered_body_is_rejected(self):
        response = self.post(tamper=lambda raw: raw.replace(b'"id": 1', b'"id": 2'))
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.get_json()["reason"], "bad_signature")

    def test_missing_headers_are_rejected(self):
        response = self.client.post("/api/log", json={"event_id": "x", "id": 1})
        self.assertEqual(response.status_code, 401)

    def test_invalid_payload_is_rejected_after_auth(self):
        response = self.post(body={"event_id": "bad id with spaces", "id": 1})
        self.assertEqual(response.status_code, 400)

    def test_no_registered_device_returns_503(self):
        client = self.make_app({}).test_client()
        self.assertEqual(self.post(client=client).status_code, 503)

    def test_legacy_token_request_is_rejected(self):
        response = self.client.post(
            "/api/log",
            json={"id": 1, "time": "10:00", "date": "2026-11-21"},
            headers={"X-Device-Token": "dev-token-change-me"},
        )
        self.assertEqual(response.status_code, 401)


class ReplayTests(ApiLogTestCase):
    def test_sequence_replay_is_rejected_and_writes_nothing(self):
        self.live_face()
        self.assertEqual(self.post(sequence=5).status_code, 200)
        response = self.post(sequence=5)
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.get_json()["reason"], "sequence_replay")
        self.assertEqual(self.post(sequence=4).status_code, 401)
        self.assertEqual(self.count("fingerprint_events"), 1)

    def test_reboot_with_new_boot_id_restarts_sequence(self):
        self.live_face()
        self.assertEqual(self.post(sequence=10).status_code, 200)
        new_boot = str(uuid.uuid4())
        response = self.post(sequence=1, boot_id=new_boot)
        self.assertEqual(response.status_code, 200)
        self.assertNotEqual(response.get_json()["status"], None)

    def test_old_boot_id_is_rejected_after_reboot(self):
        old_boot = self.boot_id
        self.assertEqual(self.post(sequence=1).status_code, 200)
        self.assertEqual(self.post(sequence=1, boot_id=str(uuid.uuid4())).status_code, 200)

        response = self.post(sequence=99, boot_id=old_boot)
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.get_json()["reason"], "stale_boot_id")

    def test_idempotent_retry_returns_stored_response(self):
        self.live_face()
        body = {"event_id": "evt-retry-1", "id": 1, "confidence": 70}
        first = self.post(body=body)
        self.identity.reset()  # face gone before the retry arrives
        retry = self.post(body=body)

        self.assertEqual(retry.status_code, 200)
        self.assertEqual(retry.headers.get("X-Idempotent-Replay"), "true")
        self.assertEqual(retry.get_json(), first.get_json())
        self.assertEqual(self.count("attendance_records"), 1)
        self.assertEqual(self.count("fingerprint_events"), 1)

    def test_concurrent_retries_of_same_event_write_once(self):
        self.live_face()
        body = {"event_id": "evt-concurrent", "id": 1}
        results = []

        def send(sequence):
            client = self.app.test_client()
            results.append(self.post(body=body, sequence=sequence, client=client))

        threads = [threading.Thread(target=send, args=(seq,)) for seq in (1, 2, 3, 4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        codes = sorted(response.status_code for response in results)
        replays = [r for r in results if r.headers.get("X-Idempotent-Replay") == "true"]
        self.assertTrue(all(code in (200, 401) for code in codes), codes)
        self.assertGreaterEqual(codes.count(200), 1)
        self.assertEqual(len(replays), codes.count(200) - 1)
        self.assertEqual(self.count("attendance_records"), 1)
        self.assertEqual(self.count("fingerprint_events"), 1)

    def test_failure_inside_transaction_rolls_back(self):
        self.live_face()
        original = self.attendance._person_for_fingerprint

        def broken(connection, fingerprint_id):
            raise RuntimeError("simulated crash")

        self.attendance._person_for_fingerprint = broken
        self.app.testing = False
        response = self.post(sequence=1)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(self.count("fingerprint_events"), 0)
        self.assertEqual(self.count("device_sequences"), 0)

        self.attendance._person_for_fingerprint = original
        self.assertEqual(self.post(sequence=1).status_code, 200)  # not burnt
        self.assertEqual(self.count("attendance_records"), 1)


class TwoFactorTests(ApiLogTestCase):
    def status_for(self, fingerprint_id=1):
        body = {"event_id": f"evt-{uuid.uuid4().hex[:8]}", "id": fingerprint_id}
        response = self.post(body=body)
        self.assertEqual(response.status_code, 200, response.get_json())
        return response.get_json()["status"]

    def test_no_face(self):
        self.identity.reset(REASON_FACE_NOT_READY)
        self.assertEqual(self.status_for(), "face_not_ready")

    def test_liveness_not_passed(self):
        self.identity.reset(REASON_LIVENESS_NOT_PASSED)
        self.assertEqual(self.status_for(), "liveness_not_passed")
        self.live_face(is_real=False)
        self.assertEqual(self.status_for(), "liveness_not_passed")

    def test_face_of_other_person(self):
        self.live_face("an")
        self.assertEqual(self.status_for(1), "face_mismatch")
        self.assertEqual(self.count("attendance_records"), 0)

    def test_unknown_face(self):
        self.live_face("unknown")
        self.assertEqual(self.status_for(), "face_unknown")

    def test_fingerprint_not_matched_and_unknown_id(self):
        self.live_face()
        self.assertEqual(self.status_for(0), "fingerprint_no_match")
        self.assertEqual(self.status_for(50), "unknown_fingerprint_id")

    def test_stale_face_is_not_ready(self):
        self.live_face()
        with self.identity.lock:
            self.identity.updated_at -= 10
        self.assertEqual(self.status_for(), "face_not_ready")

    def test_second_scan_within_cooldown_is_not_recorded_twice(self):
        self.live_face()
        self.assertEqual(self.status_for(), "attendance_recorded")
        self.live_face()
        self.assertEqual(self.status_for(), "attendance_already_recorded")
        self.assertEqual(self.count("attendance_records"), 1)


class SchemaUpgradeTests(unittest.TestCase):
    def test_upgrade_keeps_old_rows_and_backs_up(self):
        with tempfile.TemporaryDirectory() as root:
            db_path = Path(root) / "attendance.sqlite3"
            with sqlite3.connect(db_path) as connection:  # schema v1 + data
                connection.execute("""CREATE TABLE fingerprint_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, fingerprint_id INTEGER NOT NULL,
                    confidence INTEGER, device_time TEXT, device_date TEXT,
                    received_at TEXT NOT NULL, raw_status TEXT NOT NULL)""")
                connection.execute(
                    "INSERT INTO fingerprint_events (fingerprint_id, received_at, raw_status)"
                    " VALUES (1, '2026-01-01T00:00:00', 'match')"
                )

            AttendanceService(db_path, {1: "trung"})
            AttendanceService(db_path, {1: "trung"})  # second start: no-op

            with sqlite3.connect(db_path) as connection:
                columns = {r[1] for r in connection.execute("PRAGMA table_info(fingerprint_events)")}
                rows = connection.execute("SELECT COUNT(*) FROM fingerprint_events").fetchone()[0]
                versions = connection.execute("SELECT version FROM schema_version").fetchall()
            backups = list(Path(root).glob("attendance.sqlite3.bak_*"))

        self.assertTrue({"device_id", "event_id", "response_payload"} <= columns)
        self.assertEqual(rows, 1)
        self.assertEqual(versions, [(2,)])
        self.assertEqual(len(backups), 1)


class RegistryTests(unittest.TestCase):
    def test_env_overrides_file_and_short_secrets_are_dropped(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "secrets.json"
            path.write_text(json.dumps({
                DEVICE: {"active_secret": "f" * 64},
                "esp32-weak": {"active_secret": "short"},
            }))
            registry = load_device_registry(
                path, {DEVICE: ("S1", "S1_OLD")}, environ={"S1": "e" * 64}
            )
        self.assertEqual(set(registry), {DEVICE})
        self.assertEqual(registry[DEVICE]["active_secret"], "e" * 64)


if __name__ == "__main__":
    unittest.main()


class RecordingLogger:
    enabled = True
    path = None

    def __init__(self):
        self.events = []

    def log(self, event, **fields):
        self.events.append((event, fields))

    def close(self):
        pass


class ApiLogTimingTests(ApiLogTestCase):
    """Plan 8.4.3: the server-side processing time of /api/log is logged."""

    def test_duration_is_logged(self):
        recorder = RecordingLogger()
        app = Flask(__name__)
        register_routes(app, FakeFrameProcessor(), self.attendance, self.identity,
                        event_logger=recorder, device_registry=self.registry)
        self.live_face()
        response = self.post(client=app.test_client())
        self.assertEqual(response.status_code, 200)

        api_logs = [fields for event, fields in recorder.events if event == "api_log"]
        self.assertEqual(len(api_logs), 1)
        self.assertIsInstance(api_logs[0]["duration_ms"], float)
        self.assertGreater(api_logs[0]["duration_ms"], 0)
        self.assertEqual(api_logs[0]["status"], "attendance_recorded")
