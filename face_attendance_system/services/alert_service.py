"""Recent alerts for the dashboard: suspected fraud and failed scans.

Kept in memory only (a restart clears the list); every alert is also written
to the biometric log as an "alert" event. Alerts only inform: they never
change a liveness, recognition or attendance decision.
"""

from collections import deque
from dataclasses import dataclass
import threading
import time
import uuid

from services.biometric_log_service import NullLogger

DANGER = "danger"  # suspected fraud
WARNING = "warning"  # failed scan or technical problem

# Repeats of the same alert within this time update one entry (count + 1).
REPEAT_WINDOW_SECONDS = 30.0


@dataclass(frozen=True)
class AlertType:
    level: str
    title: str
    detail: str
    # 0: every occurrence is a separate entry (one per fingerprint scan).
    repeat_window: float = REPEAT_WINDOW_SECONDS
    # Two ASCII lines of at most 16 characters for the ESP32 LCD. None when the
    # ESP32 already shows its own text (fingerprint) or cannot help (requests).
    lcd: tuple = None


ALERT_TYPES = {
    # Face, raised by FrameProcessorService.
    "blink_not_by_locked_person": AlertType(
        DANGER, "Nghi dùng ảnh hoặc tráo người",
        "Lúc nhắm mắt, khuôn mặt không khớp với {person}. Đã hủy phiên.",
        lcd=("! NGHI GIAN LAN", "Khong dung nguoi"),
    ),
    "identity_changed": AlertType(
        DANGER, "Nghi tráo người",
        "Khuôn mặt đổi từ {person} sang {other_person} giữa chừng. Đã hủy phiên.",
        lcd=("! NGHI GIAN LAN", "Doi khuon mat"),
    ),
    "challenge_no_blink": AlertType(
        DANGER, "Nghi dùng ảnh tĩnh",
        "Nhận ra mặt {person} nhưng hết giờ mà không nhắm mắt lần nào.",
        lcd=("! NGHI DUNG ANH", "Hay chop mat"),
    ),
    "challenge_incomplete": AlertType(
        WARNING, "Chớp mắt chưa đạt",
        "{person} đã hết giờ. Nhắm mắt chậm khoảng 1 giây rồi mở, làm lại.",
        lcd=("Chop mat chua du", "Nham cham 1 giay"),
    ),
    "face_not_recognized": AlertType(
        WARNING, "Không nhận ra khuôn mặt",
        "Người này chưa đăng ký, hoặc đứng xa, nghiêng mặt, thiếu sáng.",
        lcd=("Khong nhan ra", "khuon mat"),
    ),
    "multiple_faces": AlertType(
        WARNING, "Có nhiều khuôn mặt",
        "Chỉ để một người đứng trước camera.",
        lcd=("Nhieu khuon mat", "Chi mot nguoi"),
    ),
    "camera_error": AlertType(
        WARNING, "Lỗi xử lý hình ảnh",
        "Không xử lý được hình từ camera. Xem log của service.",
        lcd=("Loi camera", "Kiem tra Pi"),
    ),
    # Fingerprint scans: same codes as the /api/log decision status.
    "face_mismatch": AlertType(
        DANGER, "Nghi chấm công hộ",
        "Vân tay của {person} nhưng trước camera là {other_person}. "
        "Không ghi chấm công.",
        repeat_window=0,
    ),
    "face_unknown": AlertType(
        WARNING, "Quét vân tay nhưng không nhận ra mặt",
        "Vân tay của {person}, khuôn mặt không khớp ai. Không ghi chấm công.",
        repeat_window=0,
    ),
    "face_not_ready": AlertType(
        WARNING, "Quét vân tay khi chưa có khuôn mặt",
        "{person} cần nhìn vào camera rồi quét lại. Không ghi chấm công.",
        repeat_window=0,
    ),
    "liveness_not_passed": AlertType(
        WARNING, "Quét vân tay khi chưa chớp mắt",
        "{person} cần chớp mắt xong rồi mới quét. Không ghi chấm công.",
        repeat_window=0,
    ),
    "fingerprint_no_match": AlertType(
        WARNING, "Vân tay không khớp",
        "Đặt lại ngón tay. Nếu vẫn lỗi thì ngón này chưa được đăng ký.",
        repeat_window=0,
    ),
    "unknown_fingerprint_id": AlertType(
        WARNING, "Vân tay chưa gán cho ai",
        "ID {fingerprint_id} có trong cảm biến nhưng máy chủ chưa gán tên.",
        repeat_window=0,
    ),
    # Reported by the ESP32 through /api/enroll-failed.
    "enroll_failed": AlertType(
        WARNING, "Đăng ký vân tay lỗi", "{reason}", repeat_window=0,
    ),
    # Rejected /api/log requests (HTTP 401). Nothing in them is trusted, so
    # the text does not quote the request.
    "request_replayed": AlertType(
        DANGER, "Nghi phát lại yêu cầu cũ",
        "Máy chủ đã từ chối một yêu cầu quét vân tay từng được gửi trước đó.",
    ),
    "request_forged": AlertType(
        DANGER, "Nghi giả mạo thiết bị",
        "Yêu cầu quét vân tay có thiết bị hoặc chữ ký không hợp lệ. Đã từ chối.",
    ),
    "device_clock": AlertType(
        WARNING, "Giờ của ESP32 bị lệch",
        "Đã từ chối lượt quét vì giờ thiết bị lệch với máy chủ. Kiểm tra mạng.",
    ),
}

# Error codes of the ESP32 (enrollFail in main.cpp).
ENROLL_ERRORS = {
    "no_free_id": "Hết ID trống, hoặc cảm biến không trả lời.",
    "invalid_id": "ID nằm ngoài khoảng cho phép.",
    "id_used": "ID {id} đã có vân tay. Xóa ID này trước rồi đăng ký lại.",
    "comm_error": "ID {id}: cảm biến không trả lời.",
    "timeout": "ID {id}: hết thời gian chờ đặt ngón tay.",
    "blurry": "ID {id}: ảnh vân tay bị mờ. Lau ngón tay rồi thử lại.",
    "finger_exists": "Ngón tay này đã được đăng ký ở ID {id}.",
    "mismatch": "ID {id}: hai lần đặt ngón tay không khớp nhau. Thử lại.",
    "create_error": "ID {id}: cảm biến không tạo được mẫu.",
    "store_error": "ID {id}: cảm biến không lưu được mẫu.",
}

_REJECTED_REQUEST_CODES = {
    "sequence_replay": "request_replayed",
    "stale_boot_id": "request_replayed",
    "timestamp_out_of_window": "device_clock",
}


class _Fields(dict):
    """A missing field must not break the attendance response."""

    def __missing__(self, key):
        return "?"


class AlertService:
    def __init__(self, event_logger=None, max_alerts=30, clock=time.monotonic):
        self.event_logger = event_logger or NullLogger()
        self.clock = clock
        # Lets the dashboard notice that the ids started again after a restart.
        self.instance = uuid.uuid4().hex
        self._lock = threading.Lock()
        self._alerts = deque(maxlen=max_alerts)
        self._next_id = 1

    def add(self, code, **fields):
        """Record one alert. A code without an AlertType is ignored."""
        alert_type = ALERT_TYPES.get(code)
        if alert_type is None:
            return
        detail = alert_type.detail.format_map(_Fields(fields))
        now = self.clock()

        with self._lock:
            alert = next(
                (
                    item
                    for item in reversed(self._alerts)
                    if item["code"] == code
                    and item["detail"] == detail
                    and now - item["_updated"] < alert_type.repeat_window
                ),
                None,
            )
            if alert is not None:
                self._alerts.remove(alert)
                alert = {**alert, "count": alert["count"] + 1}
            else:
                alert = {
                    "id": self._next_id,
                    "code": code,
                    "level": alert_type.level,
                    "title": alert_type.title,
                    "detail": detail,
                    "count": 1,
                }
                self._next_id += 1
            alert["time"] = time.time()
            alert["_updated"] = now
            self._alerts.append(alert)

        self.event_logger.log(
            "alert", code=code, level=alert_type.level, count=alert["count"], **fields
        )

    def add_api_result(self, http_status, body):
        """Alert for one /api/log response; successful scans add nothing."""
        if http_status == 401:
            self.add_rejected_request(body.get("reason"))
        elif http_status == 200:
            self.add(
                body.get("status"),
                person=body.get("fingerprint_person_id"),
                other_person=body.get("current_face_person_id"),
                fingerprint_id=body.get("fingerprint_id"),
            )

    def add_rejected_request(self, reason):
        self.add(_REJECTED_REQUEST_CODES.get(reason, "request_forged"))

    def add_enroll_failure(self, error, enroll_id):
        self.add(
            "enroll_failed",
            reason=ENROLL_ERRORS[error].format(id=enroll_id),
            error=error,
            fingerprint_id=enroll_id,
        )

    def latest_for_lcd(self):
        """Newest alert that has an LCD text; {"key": None} when there is none.

        "key" changes with every new alert and every repeat, so the ESP32
        shows each one once. No names: the LCD is readable by anyone.
        """
        with self._lock:
            for alert in reversed(self._alerts):
                lines = ALERT_TYPES[alert["code"]].lcd
                if lines is not None:
                    return {
                        "key": f"{self.instance[:8]}-{alert['id']}-{alert['count']}",
                        "age": round(self.clock() - alert["_updated"], 1),
                        "level": alert["level"],
                        "line1": lines[0],
                        "line2": lines[1],
                    }
        return {"key": None}

    def recent(self):
        """Newest first."""
        with self._lock:
            return [
                {key: value for key, value in alert.items() if key != "_updated"}
                for alert in reversed(self._alerts)
            ]
