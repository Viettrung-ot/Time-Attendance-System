import logging
import json
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

# Additive schema upgrade for the ESP32 HMAC protocol (Plan 4.3-4.4).
# Version 2 only adds tables/columns/indexes (no data is rewritten); the
# NOT NULL table rebuild of Plan 5.1 is a later migration.
SCHEMA_VERSION = 2
SCHEMA_NAME = "002_device_auth_additive"

FINGERPRINT_EVENT_COLUMNS = {
    "device_id": "TEXT",
    "event_id": "TEXT",
    "boot_id": "TEXT",
    "device_sequence": "INTEGER",
    "decision_status": "TEXT",
    "response_payload": "TEXT",
    "attendance_record_id": "INTEGER",
}
ATTENDANCE_RECORD_COLUMNS = {
    "liveness_status": "TEXT",
    "face_session_id": "TEXT",
}


class ReplayError(Exception):
    """Boot id / sequence check failed (request must be rejected)."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class _ClosingConnection(sqlite3.Connection):
    """``with connect() as c:`` commits (or rolls back) and then closes.

    The plain sqlite3 context manager only ends the transaction and leaves
    the connection open until garbage collection.
    """

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


class AttendanceService:
    def __init__(self, db_path, fingerprint_person_map, cooldown_seconds=60):
        self.db_path = Path(db_path)
        self.fingerprint_person_map = fingerprint_person_map
        self.cooldown_seconds = cooldown_seconds

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_database()
        self.upgrade_schema()
        self.seed_defaults()

    def connect(self):
        connection = sqlite3.connect(
            self.db_path, timeout=5.0, factory=_ClosingConnection
        )
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        return connection

    def connect_rows(self):
        connection = self.connect()
        connection.row_factory = sqlite3.Row
        return connection

    def now_text(self):
        return datetime.now().isoformat(timespec="seconds")

    def initialize_database(self):
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS persons (
                    person_id TEXT PRIMARY KEY,
                    display_name TEXT,
                    created_at TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS fingerprint_mappings (
                    fingerprint_id INTEGER PRIMARY KEY,
                    person_id TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (person_id) REFERENCES persons(person_id)
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS fingerprint_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fingerprint_id INTEGER NOT NULL,
                    confidence INTEGER,
                    device_time TEXT,
                    device_date TEXT,
                    received_at TEXT NOT NULL,
                    raw_status TEXT NOT NULL
                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS attendance_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id TEXT NOT NULL,
                    fingerprint_id INTEGER NOT NULL,
                    face_similarity REAL,
                    fingerprint_confidence INTEGER,
                    recorded_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    FOREIGN KEY (person_id) REFERENCES persons(person_id)
                )
            """)

    # ------------------------------------------------------------------
    # Schema upgrade
    # ------------------------------------------------------------------
    @staticmethod
    def _columns(connection, table):
        return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}

    def _schema_version(self, connection):
        connection.execute("""
            CREATE TABLE IF NOT EXISTS schema_version (
                version INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                applied_at TEXT NOT NULL
            )
        """)
        row = connection.execute("SELECT MAX(version) FROM schema_version").fetchone()
        return row[0] or 1

    def backup_database(self, suffix=None):
        """Consistent copy (includes WAL content) via the SQLite backup API."""
        suffix = suffix or time.strftime("%Y%m%d_%H%M%S")
        backup_path = self.db_path.with_name(f"{self.db_path.name}.bak_{suffix}")
        source = self.connect()
        target = sqlite3.connect(backup_path)
        try:
            source.backup(target)
        finally:
            target.close()
            source.close()
        return backup_path

    def upgrade_schema(self):
        with self.connect() as connection:
            if self._schema_version(connection) >= SCHEMA_VERSION:
                return

        backup_path = self.backup_database()
        logger.info("Database backup before schema upgrade: %s", backup_path)

        connection = self.connect()
        connection.isolation_level = None
        try:
            connection.execute("BEGIN IMMEDIATE")
            existing = self._columns(connection, "fingerprint_events")
            for column, kind in FINGERPRINT_EVENT_COLUMNS.items():
                if column not in existing:
                    connection.execute(
                        f"ALTER TABLE fingerprint_events ADD COLUMN {column} {kind}"
                    )
            existing = self._columns(connection, "attendance_records")
            for column, kind in ATTENDANCE_RECORD_COLUMNS.items():
                if column not in existing:
                    connection.execute(
                        f"ALTER TABLE attendance_records ADD COLUMN {column} {kind}"
                    )

            connection.execute("""
                CREATE TABLE IF NOT EXISTS device_boot_sessions (
                    device_id TEXT NOT NULL,
                    boot_id TEXT NOT NULL,
                    first_seen_at TEXT NOT NULL,
                    PRIMARY KEY (device_id, boot_id)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS device_sequences (
                    device_id TEXT NOT NULL,
                    boot_id TEXT NOT NULL,
                    last_sequence INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (device_id, boot_id)
                )
            """)
            connection.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_fingerprint_events_device_event
                ON fingerprint_events(device_id, event_id)
                WHERE event_id IS NOT NULL
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_attendance_records_recorded_at
                ON attendance_records(recorded_at)
            """)
            connection.execute("""
                CREATE INDEX IF NOT EXISTS idx_fingerprint_events_received_at
                ON fingerprint_events(received_at)
            """)
            connection.execute(
                "INSERT INTO schema_version (version, name, applied_at) VALUES (?, ?, ?)",
                (SCHEMA_VERSION, SCHEMA_NAME, self.now_text()),
            )
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()

    def seed_defaults(self):
        created_at = self.now_text()

        with self.connect() as connection:
            for fingerprint_id, person_id in self.fingerprint_person_map.items():
                connection.execute(
                    """
                    INSERT OR IGNORE INTO persons (
                        person_id,
                        display_name,
                        created_at
                    )
                    VALUES (?, ?, ?)
                    """,
                    (person_id, person_id, created_at),
                )

                connection.execute(
                    """
                    INSERT OR IGNORE INTO fingerprint_mappings (
                        fingerprint_id,
                        person_id,
                        device_id,
                        created_at
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        fingerprint_id,
                        person_id,
                        "esp32-as608-01",
                        created_at,
                    ),
                )

    # ------------------------------------------------------------------
    # Fingerprint event transaction (Plan 4.4)
    # ------------------------------------------------------------------
    @staticmethod
    def _person_for_fingerprint(connection, fingerprint_id):
        row = connection.execute(
            "SELECT person_id FROM fingerprint_mappings WHERE fingerprint_id = ?",
            (fingerprint_id,),
        ).fetchone()
        return row[0] if row else None

    @staticmethod
    def _check_boot_and_sequence(connection, device_id, boot_id, sequence, now_text):
        current = connection.execute(
            """
            SELECT boot_id FROM device_boot_sessions
            WHERE device_id = ?
            ORDER BY rowid DESC LIMIT 1
            """,
            (device_id,),
        ).fetchone()
        known = connection.execute(
            "SELECT last_sequence FROM device_sequences WHERE device_id = ? AND boot_id = ?",
            (device_id, boot_id),
        ).fetchone()

        if known is None:
            seen = connection.execute(
                "SELECT 1 FROM device_boot_sessions WHERE device_id = ? AND boot_id = ?",
                (device_id, boot_id),
            ).fetchone()
            if seen is not None:
                raise ReplayError("stale_boot_id")
            # First request of a new boot: it becomes the current boot.
            connection.execute(
                "INSERT INTO device_boot_sessions (device_id, boot_id, first_seen_at) VALUES (?, ?, ?)",
                (device_id, boot_id, now_text),
            )
            connection.execute(
                """
                INSERT INTO device_sequences (device_id, boot_id, last_sequence, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (device_id, boot_id, sequence, now_text),
            )
            return

        if current is None or current[0] != boot_id:
            raise ReplayError("stale_boot_id")
        if sequence <= known[0]:
            raise ReplayError("sequence_replay")
        connection.execute(
            """
            UPDATE device_sequences SET last_sequence = ?, updated_at = ?
            WHERE device_id = ? AND boot_id = ?
            """,
            (sequence, now_text, device_id, boot_id),
        )

    def _recently_recorded(self, connection, person_id, now):
        since = (now - timedelta(seconds=self.cooldown_seconds)).isoformat(timespec="seconds")
        row = connection.execute(
            """
            SELECT 1 FROM attendance_records
            WHERE person_id = ? AND status = 'matched' AND recorded_at >= ?
            LIMIT 1
            """,
            (person_id, since),
        ).fetchone()
        return row is not None

    def accept_device_request(self, device_request):
        """Replay check for a device request that stores nothing else.

        Raises ReplayError on boot id / sequence replay.
        """
        connection = self.connect()
        connection.isolation_level = None  # explicit transaction control
        try:
            connection.execute("BEGIN IMMEDIATE")
            self._check_boot_and_sequence(
                connection,
                device_request.device_id,
                device_request.boot_id,
                device_request.sequence,
                datetime.now().isoformat(timespec="seconds"),
            )
            connection.execute("COMMIT")
        except Exception:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()

    def process_fingerprint_event(self, device_request, event, decide):
        """Atomic replay check + idempotency + 2FA decision + insert.

        device_request: authenticated DeviceRequest (device_id, boot_id, ...)
        event: dict with event_id, fingerprint_id, confidence, device_time,
               device_date
        decide(fingerprint_person_id) -> decision dict (two_factor_service);
               called inside the transaction, after the replay checks.

        Returns (response_payload: dict, idempotent_replay: bool).
        Raises ReplayError (nothing is written) on boot id / sequence replay.
        """
        now = datetime.now()
        now_text = now.isoformat(timespec="seconds")
        connection = self.connect()
        connection.isolation_level = None  # explicit transaction control

        try:
            connection.execute("BEGIN IMMEDIATE")

            self._check_boot_and_sequence(
                connection,
                device_request.device_id,
                device_request.boot_id,
                device_request.sequence,
                now_text,
            )

            existing = connection.execute(
                """
                SELECT response_payload FROM fingerprint_events
                WHERE device_id = ? AND event_id = ?
                """,
                (device_request.device_id, event["event_id"]),
            ).fetchone()
            if existing is not None:
                connection.execute("COMMIT")
                return json.loads(existing[0]), True

            person_id = self._person_for_fingerprint(connection, event["fingerprint_id"])
            decision = dict(decide(person_id))
            record = decision.pop("record", False)

            if record and self._recently_recorded(connection, person_id, now):
                decision["status"] = "attendance_already_recorded"
                record = False

            response = {**decision, "event_id": event["event_id"]}
            cursor = connection.execute(
                """
                INSERT INTO fingerprint_events (
                    fingerprint_id, confidence, device_time, device_date,
                    received_at, raw_status, device_id, event_id, boot_id,
                    device_sequence, decision_status, response_payload
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event["fingerprint_id"],
                    event.get("confidence"),
                    event.get("device_time"),
                    event.get("device_date"),
                    now_text,
                    "no_match" if event["fingerprint_id"] == 0 else "match",
                    device_request.device_id,
                    event["event_id"],
                    device_request.boot_id,
                    device_request.sequence,
                    response["status"],
                    json.dumps(response, ensure_ascii=False),
                ),
            )
            event_row_id = cursor.lastrowid

            if record:
                cursor = connection.execute(
                    """
                    INSERT INTO attendance_records (
                        person_id, fingerprint_id, face_similarity,
                        fingerprint_confidence, recorded_at, status,
                        liveness_status, face_session_id
                    )
                    VALUES (?, ?, ?, ?, ?, 'matched', ?, ?)
                    """,
                    (
                        person_id,
                        event["fingerprint_id"],
                        decision.get("face_similarity"),
                        event.get("confidence"),
                        now_text,
                        decision.get("liveness_status"),
                        decision.get("face_session_id"),
                    ),
                )
                record_id = cursor.lastrowid
                response["attendance_record_id"] = record_id
                connection.execute(
                    """
                    UPDATE fingerprint_events
                    SET attendance_record_id = ?, response_payload = ?
                    WHERE id = ?
                    """,
                    (record_id, json.dumps(response, ensure_ascii=False), event_row_id),
                )

            connection.execute("COMMIT")
            return response, False
        except Exception:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()

    # ------------------------------------------------------------------
    # Dashboard queries
    # ------------------------------------------------------------------
    def get_persons(self):
        with self.connect_rows() as connection:
            return [
                {"person_id": row["person_id"], "display_name": row["display_name"]}
                for row in connection.execute(
                    "SELECT person_id, display_name FROM persons ORDER BY person_id"
                )
            ]

    def get_recent_attendance(self, limit=20):
        with self.connect_rows() as connection:
            rows = connection.execute(
                """
                SELECT
                    person_id,
                    fingerprint_id,
                    face_similarity,
                    fingerprint_confidence,
                    recorded_at,
                    status
                FROM attendance_records
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [dict(row) for row in rows]

    def get_recent_fingerprint_events(self, limit=20):
        with self.connect_rows() as connection:
            rows = connection.execute(
                """
                SELECT
                    fingerprint_id,
                    confidence,
                    device_time,
                    device_date,
                    received_at,
                    COALESCE(decision_status, raw_status) AS raw_status
                FROM fingerprint_events
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [dict(row) for row in rows]

    def get_today_summary(self):
        today = datetime.now().date()
        start = today.isoformat()
        end = (today + timedelta(days=1)).isoformat()

        with self.connect() as connection:
            attendance_count = connection.execute(
                "SELECT COUNT(*) FROM attendance_records WHERE recorded_at >= ? AND recorded_at < ?",
                (start, end),
            ).fetchone()[0]

            fingerprint_event_count = connection.execute(
                "SELECT COUNT(*) FROM fingerprint_events WHERE received_at >= ? AND received_at < ?",
                (start, end),
            ).fetchone()[0]

            matched_people_count = connection.execute(
                """
                SELECT COUNT(DISTINCT person_id)
                FROM attendance_records
                WHERE recorded_at >= ? AND recorded_at < ? AND status = ?
                """,
                (start, end, "matched"),
            ).fetchone()[0]

            last_attendance = connection.execute(
                """
                SELECT person_id, fingerprint_id, recorded_at, status
                FROM attendance_records
                ORDER BY id DESC
                LIMIT 1
                """
            ).fetchone()

        return {
            "attendance_count": attendance_count,
            "fingerprint_event_count": fingerprint_event_count,
            "matched_people_count": matched_people_count,
            "last_attendance": {
                "person_id": last_attendance[0],
                "fingerprint_id": last_attendance[1],
                "recorded_at": last_attendance[2],
                "status": last_attendance[3],
            } if last_attendance is not None else None,
        }
