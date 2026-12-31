from flask import Response, g, jsonify, render_template, request

import json
import logging
import re
import subprocess
import time
from pathlib import Path

from config import (
    WORK_START,
    DEVICE_MAX_BODY_BYTES,
    DEVICE_TIMESTAMP_TOLERANCE_SECONDS,
    FACE_FINGERPRINT_MATCH_WINDOW_SECONDS,
)
from services.alert_service import ENROLL_ERRORS, AlertService
from services.attendance_service import ReplayError
from services.device_auth_service import DeviceAuthError, authenticate_request
from services.two_factor_service import evaluate_two_factor
from services.export_service import (
    XLSX_MIME,
    build_attendance_workbook,
    export_filename,
    parse_export_request,
    parse_work_start,
)

EVENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

logger = logging.getLogger(__name__)


def app_version():
    """Short git commit of the running code, for the export "Thông tin" sheet."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True, text=True, timeout=2, check=True,
        )
        return result.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def parse_fingerprint_event(raw_body):
    """Validate the JSON body of /api/log. Raises ValueError."""
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError("body must be JSON") from None
    if not isinstance(payload, dict):
        raise ValueError("body must be a JSON object")

    event_id = payload.get("event_id")
    if not isinstance(event_id, str) or not EVENT_ID_PATTERN.match(event_id):
        raise ValueError("event_id must match [A-Za-z0-9_-]{1,64}")

    fingerprint_id = payload.get("id")
    if not isinstance(fingerprint_id, int) or isinstance(fingerprint_id, bool):
        raise ValueError("id must be an integer")
    if not 0 <= fingerprint_id <= 127:
        raise ValueError("id must be between 0 and 127")

    confidence = payload.get("confidence")
    if confidence is not None and (
        not isinstance(confidence, int) or isinstance(confidence, bool)
    ):
        raise ValueError("confidence must be an integer")

    device_time = payload.get("time")
    device_date = payload.get("date")
    for name, value in (("time", device_time), ("date", device_date)):
        if value is not None and (not isinstance(value, str) or len(value) > 32):
            raise ValueError(f"{name} must be a short string")

    return {
        "event_id": event_id,
        "fingerprint_id": fingerprint_id,
        "confidence": confidence,
        "device_time": device_time,
        "device_date": device_date,
    }


def parse_enroll_failure(raw_body):
    """Validate the JSON body of /api/enroll-failed. Raises ValueError.

    The fields differ from /api/log on purpose: a signed body of one endpoint
    is never valid on the other.
    """
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ValueError("body must be JSON") from None
    if not isinstance(payload, dict) or payload.get("type") != "enroll_failed":
        raise ValueError("type must be enroll_failed")

    enroll_id = payload.get("enroll_id")
    if not isinstance(enroll_id, int) or isinstance(enroll_id, bool):
        raise ValueError("enroll_id must be an integer")
    if not 0 <= enroll_id <= 127:
        raise ValueError("enroll_id must be between 0 and 127")

    error = payload.get("error")
    if not isinstance(error, str) or error not in ENROLL_ERRORS:
        raise ValueError("unknown error code")
    return error, enroll_id


def generate_frames(frame_processor):
    last_sequence = -1

    while True:
        sequence, jpeg = frame_processor.wait_for_frame(last_sequence)

        # wait_for_frame returns at once after stop(): end the stream
        # instead of spinning until the process exits.
        if frame_processor.stop_event.is_set():
            return

        if jpeg is None:
            continue

        if sequence == last_sequence:
            continue

        last_sequence = sequence

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n"
            + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
            + jpeg
            + b"\r\n"
        )

def register_routes(
    app, 
    frame_processor,
    attendance_service=None,
    identity_state_service=None,
    event_logger=None,
    device_registry=None,
    alert_service=None,
):
    alert_service = alert_service or AlertService()

    @app.before_request
    def start_api_log_timer():
        if request.path == "/api/log":
            g.api_log_started = time.perf_counter()

    @app.after_request
    def log_api_log_decision(response):
        if request.path != "/api/log":
            return response

        # Server-side processing time: HMAC + replay checks + SQLite
        # transaction + 2FA decision (Plan 8.4.3).
        started = g.get("api_log_started")
        duration_ms = (
            round((time.perf_counter() - started) * 1000.0, 2)
            if started is not None
            else None
        )

        payload = request.get_json(silent=True)
        body = response.get_json(silent=True) or {}

        # One operational line per ESP32 request (journald). No secrets,
        # signatures or raw bodies.
        log_level = logging.INFO if response.status_code < 400 else logging.WARNING
        logger.log(
            log_level,
            "/api/log %s device=%s finger=%s status=%s reason=%s replay=%s ms=%s",
            response.status_code,
            request.headers.get("X-Device-ID"),
            payload.get("id") if isinstance(payload, dict) else None,
            body.get("status") or body.get("error"),
            body.get("reason"),
            response.headers.get("X-Idempotent-Replay") == "true",
            duration_ms,
        )

        replayed = response.headers.get("X-Idempotent-Replay") == "true"
        if not replayed:  # a retry of the same scan is not a second alert
            alert_service.add_api_result(response.status_code, body)

        if event_logger is None:
            return response

        event_logger.log(
            "api_log",
            http_status=response.status_code,
            duration_ms=duration_ms,
            device_id=request.headers.get("X-Device-ID"),
            sequence=request.headers.get("X-Sequence"),
            idempotent_replay=replayed,
            reason=body.get("reason"),
            request=payload if isinstance(payload, dict) else None,
            status=body.get("status"),
            error=body.get("error"),
            matched=body.get("matched"),
            fingerprint_person_id=body.get("fingerprint_person_id"),
            face_person_id=body.get("current_face_person_id"),
            face_similarity=body.get("face_similarity"),
            identity=(
                identity_state_service.get_current()
                if identity_state_service is not None
                else None
            ),
            liveness=frame_processor.health().get("last_liveness"),
        )
        return response

    @app.get("/health")
    def health():
        status = frame_processor.health()
        http_status = 200 if status["running"] and status["last_error"] is None else 503
        return jsonify(status), http_status

    @app.get("/api/liveness/current")
    def current_liveness():
        return jsonify(frame_processor.health().get("last_liveness"))

    @app.get("/api/biometric/current")
    def current_biometric_state():
        identity = (
            identity_state_service.get_current()
            if identity_state_service is not None
            else None
        )
        return jsonify({
            "identity": identity,
            "liveness": frame_processor.health().get("last_liveness"),
        })

    @app.get("/api/alerts/recent")
    def recent_alerts():
        return jsonify({
            "instance": alert_service.instance,
            "alerts": alert_service.recent(),
        })

    @app.get("/api/alerts/lcd")
    def lcd_alert():
        return jsonify(alert_service.latest_for_lcd())

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/stream.mjpg")
    def stream():
        return Response(
            generate_frames(
                frame_processor
            ),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/api/dashboard/summary")
    def dashboard_summary():
        if attendance_service is None:
            return jsonify({"error": "Attendance service is not configured"}), 503

        return jsonify(attendance_service.get_today_summary())

    @app.get("/api/attendance/recent")
    def recent_attendance():
        if attendance_service is None:
            return jsonify({"error": "Attendance service is not configured"}), 503

        return jsonify(attendance_service.get_recent_attendance(limit=20))

    @app.get("/api/fingerprint-events/recent")
    def recent_fingerprint_events():
        if attendance_service is None:
            return jsonify({"error": "Attendance service is not configured"}), 503

        return jsonify(attendance_service.get_recent_fingerprint_events(limit=20))

    work_start = parse_work_start(WORK_START)  # fail at startup if malformed
    version = app_version()

    @app.get("/api/persons")
    def list_persons():
        if attendance_service is None:
            return jsonify({"error": "Attendance service is not configured"}), 503
        return jsonify(attendance_service.get_persons())

    @app.get("/api/export/attendance.xlsx")
    def export_attendance():
        # Personal data: must move behind the admin login once the
        # dashboard has one (Plan Mục 9.4, tồn đọng E6).
        if attendance_service is None:
            return jsonify({"error": "Attendance service is not configured"}), 503
        try:
            export_request = parse_export_request(
                request.args.get("from"),
                request.args.get("to"),
                request.args.get("person_id"),
                request.args.get("include_events"),
            )
        except ValueError as error:
            return jsonify({"error": "invalid_request", "message": str(error)}), 400

        content, stats = build_attendance_workbook(
            attendance_service.db_path,
            export_request,
            work_start=work_start,
            app_version=version,
        )
        logger.info(
            "Excel export from=%s to=%s person=%s events=%s records=%d client=%s",
            export_request.date_from,
            export_request.date_to,
            export_request.person_id or "all",
            export_request.include_events,
            stats["records"],
            request.remote_addr,
        )
        filename = export_filename(export_request)
        return Response(
            content,
            mimetype=XLSX_MIME,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/identity/current")
    def current_identity():
        if identity_state_service is None:
            return jsonify({"error": "Identity state service is not configured"}), 503

        return jsonify(identity_state_service.get_current())

    def read_device_request():
        """Size, headers, timestamp drift and HMAC signature (no DB access).

        Returns (device_request, raw_body, None) or (None, None, response).
        """
        if not device_registry:
            return None, None, (jsonify({"error": "no_device_registered"}), 503)

        too_large = (jsonify({"error": "payload_too_large"}), 413)
        if (request.content_length or 0) > DEVICE_MAX_BODY_BYTES:
            return None, None, too_large
        raw_body = request.get_data(cache=True)
        if len(raw_body) > DEVICE_MAX_BODY_BYTES:
            return None, None, too_large

        try:
            device_request = authenticate_request(
                request.headers,
                raw_body,
                device_registry,
                DEVICE_TIMESTAMP_TOLERANCE_SECONDS,
            )
        except DeviceAuthError as error:
            return None, None, (
                jsonify({"error": "unauthorized", "reason": error.reason}), 401
            )
        return device_request, raw_body, None

    @app.post("/api/enroll-failed")
    def enroll_failed():
        """ESP32 could not enroll a finger: show it on the dashboard."""
        if attendance_service is None:
            return jsonify({"error": "service_not_configured"}), 503

        device_request, raw_body, rejected = read_device_request()
        if rejected is not None:
            body, status = rejected
            if status == 401:
                alert_service.add_rejected_request(body.get_json().get("reason"))
            return rejected
        try:
            error_code, enroll_id = parse_enroll_failure(raw_body)
        except ValueError as error:
            return jsonify({"error": "invalid_payload", "reason": str(error)}), 400
        try:
            attendance_service.accept_device_request(device_request)
        except ReplayError as error:
            alert_service.add_rejected_request(error.reason)
            return jsonify({"error": "unauthorized", "reason": error.reason}), 401

        logger.warning(
            "Fingerprint enrollment failed device=%s id=%s error=%s",
            device_request.device_id, enroll_id, error_code,
        )
        alert_service.add_enroll_failure(error_code, enroll_id)
        return jsonify({"status": "ok"})

    @app.post("/api/log")
    def api_log():
        """ESP32 fingerprint event with HMAC auth + face 2FA (Plan 4.4)."""
        if attendance_service is None or identity_state_service is None:
            return jsonify({"error": "service_not_configured"}), 503

        # 1. Outside the DB: size, headers, timestamp drift, HMAC signature.
        device_request, raw_body, rejected = read_device_request()
        if rejected is not None:
            return rejected

        try:
            event = parse_fingerprint_event(raw_body)
        except ValueError as error:
            return jsonify({"error": "invalid_payload", "reason": str(error)}), 400

        # 2. Inside one SQLite transaction: boot/sequence replay check,
        #    idempotency, 2FA decision on a frozen snapshot, inserts.
        def decide(fingerprint_person_id):
            snapshot = identity_state_service.get_attendance_snapshot(
                FACE_FINGERPRINT_MATCH_WINDOW_SECONDS
            )
            return evaluate_two_factor(
                snapshot, event["fingerprint_id"], fingerprint_person_id
            )

        try:
            response_payload, replayed = attendance_service.process_fingerprint_event(
                device_request, event, decide
            )
        except ReplayError as error:
            return jsonify({"error": "unauthorized", "reason": error.reason}), 401

        response = jsonify(response_payload)
        if replayed:
            response.headers["X-Idempotent-Replay"] = "true"
        return response
