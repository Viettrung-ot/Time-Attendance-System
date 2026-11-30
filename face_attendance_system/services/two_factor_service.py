"""Face + fingerprint (2FA) decision, pure function of a frozen snapshot.

Response fields "message", "name", "matched" and "status" are what the
ESP32 firmware displays; keep them stable.
"""

from services.identity_state_service import (
    REASON_FACE_UNKNOWN,
    REASON_LIVENESS_NOT_PASSED,
)

STATUS_FINGERPRINT_NO_MATCH = "fingerprint_no_match"
STATUS_UNKNOWN_FINGERPRINT = "unknown_fingerprint_id"
STATUS_FACE_NOT_READY = "face_not_ready"
STATUS_LIVENESS_NOT_PASSED = "liveness_not_passed"
STATUS_FACE_UNKNOWN = "face_unknown"
STATUS_FACE_MISMATCH = "face_mismatch"
STATUS_RECORDED = "attendance_recorded"
STATUS_ALREADY_RECORDED = "attendance_already_recorded"


def evaluate_two_factor(snapshot, fingerprint_id, fingerprint_person_id):
    """Return the decision dict for one fingerprint event.

    decision["record"] is True only when both factors agree and the face is
    live; the caller then writes the attendance record.
    """
    base = {
        "fingerprint_id": fingerprint_id,
        "fingerprint_person_id": fingerprint_person_id,
        "current_face_person_id": snapshot.person_id,
        "face_similarity": round(snapshot.similarity, 4),
        "liveness_status": snapshot.liveness_status,
        "face_session_id": snapshot.session_id,
        "matched": False,
        "record": False,
    }

    if fingerprint_id == 0:
        return {**base, "status": STATUS_FINGERPRINT_NO_MATCH,
                "message": "No Data Found", "name": "No Data Found"}

    if fingerprint_person_id is None:
        return {**base, "status": STATUS_UNKNOWN_FINGERPRINT,
                "message": "No Data Found", "name": "No Data Found"}

    named = {**base, "message": "Success", "name": fingerprint_person_id}

    if not snapshot.is_valid:
        if snapshot.rejection_reason == REASON_LIVENESS_NOT_PASSED:
            status = STATUS_LIVENESS_NOT_PASSED
        elif snapshot.rejection_reason == REASON_FACE_UNKNOWN:
            status = STATUS_FACE_UNKNOWN
        else:  # no face, session reset or stale
            status = STATUS_FACE_NOT_READY
        return {**named, "status": status}

    if snapshot.person_id != fingerprint_person_id:
        return {**named, "status": STATUS_FACE_MISMATCH}

    return {**named, "status": STATUS_RECORDED, "matched": True, "record": True}
