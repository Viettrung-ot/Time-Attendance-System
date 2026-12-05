"""Attendance report export to Excel .xlsx (Plan Mục 9, Step 10).

Shared by the dashboard endpoint (GET /api/export/attendance.xlsx) and the
command line (tools/export_excel.py). Opens the database read-only and
never exports embeddings, images, secrets, boot ids or raw payloads.
"""

import sqlite3
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from io import BytesIO
from pathlib import Path

import xlsxwriter

MAX_RANGE_DAYS = 366
XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

# Shared with the LCD / dashboard wording (docs/esp32_protocol.md).
STATUS_LABELS = {
    "attendance_recorded": "Điểm danh thành công",
    "attendance_already_recorded": "Đã điểm danh trước đó (trong 60 s)",
    "face_not_ready": "Chưa có khuôn mặt trước camera",
    "liveness_not_passed": "Chưa vượt thử thách chớp mắt",
    "face_unknown": "Khuôn mặt chưa đăng ký",
    "face_mismatch": "Mặt không khớp vân tay",
    "fingerprint_no_match": "Vân tay không khớp",
    "unknown_fingerprint_id": "Vân tay chưa gán người",
    "matched": "Điểm danh thành công",
}

# Cells starting with these characters would be evaluated as formulas by
# Excel / LibreOffice (CSV/formula injection).
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

DATE_FORMAT = "dd/mm/yyyy"
TIME_FORMAT = "hh:mm:ss"
DATETIME_FORMAT = "dd/mm/yyyy hh:mm:ss"


@dataclass(frozen=True)
class ExportRequest:
    date_from: date
    date_to: date
    person_id: str = None
    include_events: bool = False


def parse_export_request(date_from=None, date_to=None, person_id=None,
                         include_events=None, today=None):
    """Validate query parameters; raise ValueError with a Vietnamese message.

    Defaults to the current month (1st day .. today).
    """
    today = today or date.today()
    try:
        start = date.fromisoformat(date_from) if date_from else today.replace(day=1)
        end = date.fromisoformat(date_to) if date_to else today
    except ValueError:
        raise ValueError("Ngày phải có dạng YYYY-MM-DD") from None
    if start > end:
        raise ValueError("'from' phải nhỏ hơn hoặc bằng 'to'")
    if (end - start).days + 1 > MAX_RANGE_DAYS:
        raise ValueError(f"Khoảng ngày tối đa {MAX_RANGE_DAYS} ngày")

    person_id = (person_id or "").strip() or None
    if person_id is not None and len(person_id) > 64:
        raise ValueError("person_id quá dài")

    flag = str(include_events or "").strip().lower()
    return ExportRequest(start, end, person_id, flag in {"1", "true", "yes", "on"})


def export_filename(request):
    suffix = f"_{safe_filename_part(request.person_id)}" if request.person_id else ""
    return f"cham_cong_{request.date_from.isoformat()}_{request.date_to.isoformat()}{suffix}.xlsx"


def safe_filename_part(text):
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in text)[:32]


def _text(value):
    return None if value is None else str(value)


def status_label(status):
    if status is None:
        return "Không rõ (bản ghi cũ)"
    return STATUS_LABELS.get(status, status)


def parse_stored_datetime(text):
    """Stored timestamps are local ISO strings (YYYY-MM-DDTHH:MM:SS)."""
    if not text:
        return None
    try:
        return datetime.fromisoformat(text).replace(microsecond=0, tzinfo=None)
    except ValueError:
        return None


# ----------------------------------------------------------------------
# Queries
# ----------------------------------------------------------------------
def open_readonly(db_path):
    path = Path(db_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy database: {path}")
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
    connection.row_factory = sqlite3.Row
    return connection


def _range_bounds(request):
    # ISO strings sort chronologically, so the indexed column can be
    # compared directly: [from 00:00:00, to + 1 day 00:00:00).
    return (
        request.date_from.isoformat() + "T00:00:00",
        (request.date_to + timedelta(days=1)).isoformat() + "T00:00:00",
    )


def fetch_attendance(connection, request):
    start, end = _range_bounds(request)
    sql = """
        SELECT a.id, a.person_id, p.display_name, a.fingerprint_id,
               a.face_similarity, a.fingerprint_confidence, a.recorded_at,
               a.status, a.liveness_status, a.face_session_id
        FROM attendance_records a
        LEFT JOIN persons p ON p.person_id = a.person_id
        WHERE a.recorded_at >= ? AND a.recorded_at < ?
    """
    params = [start, end]
    if request.person_id:
        sql += " AND a.person_id = ?"
        params.append(request.person_id)
    sql += " ORDER BY a.recorded_at, a.id"
    return [dict(row) for row in connection.execute(sql, params)]


def fetch_fingerprint_events(connection, request):
    start, end = _range_bounds(request)
    sql = """
        SELECT e.id, e.received_at, e.device_id, e.fingerprint_id, e.confidence,
               e.decision_status, e.attendance_record_id, m.person_id
        FROM fingerprint_events e
        LEFT JOIN fingerprint_mappings m ON m.fingerprint_id = e.fingerprint_id
        WHERE e.received_at >= ? AND e.received_at < ?
    """
    params = [start, end]
    if request.person_id:
        sql += " AND m.person_id = ?"
        params.append(request.person_id)
    sql += " ORDER BY e.received_at, e.id"
    return [dict(row) for row in connection.execute(sql, params)]


def summarize_attendance(records, work_start=None):
    """Per person and day: first/last time, count, late flag."""
    days = OrderedDict()
    for record in records:
        stamp = parse_stored_datetime(record["recorded_at"])
        if stamp is None:
            continue
        key = (record["person_id"], stamp.date())
        entry = days.get(key)
        if entry is None:
            days[key] = entry = {
                "person_id": record["person_id"],
                "display_name": record.get("display_name") or record["person_id"],
                "day": stamp.date(),
                "first": stamp.time(),
                "last": stamp.time(),
                "count": 0,
            }
        entry["first"] = min(entry["first"], stamp.time())
        entry["last"] = max(entry["last"], stamp.time())
        entry["count"] += 1

    rows = sorted(days.values(), key=lambda e: (e["person_id"], e["day"]))
    for entry in rows:
        entry["late"] = work_start is not None and entry["first"] > work_start

    totals = OrderedDict()
    for entry in rows:
        total = totals.setdefault(entry["person_id"], {
            "person_id": entry["person_id"],
            "display_name": entry["display_name"],
            "days": 0,
            "count": 0,
            "late_days": 0,
        })
        total["days"] += 1
        total["count"] += entry["count"]
        total["late_days"] += 1 if entry["late"] else 0
    return rows, list(totals.values())


# ----------------------------------------------------------------------
# Workbook (XlsxWriter: ~3x faster than openpyxl on a Pi 4, Plan 9.5)
# ----------------------------------------------------------------------
class _SheetWriter:
    """Typed cell writes; user text is never stored as a formula.

    write_string always stores text (no formula parsing). Text that starts
    like a formula also gets the quotePrefix style, so Excel / LibreOffice
    keep it as text even after someone edits the cell (formula injection).
    """

    def __init__(self, workbook, name, formats):
        self.sheet = workbook.add_worksheet(name)
        self.formats = formats

    def write(self, row, column, value, number_format=None):
        fmt = self.formats.get(number_format)
        if value is None:
            return
        if isinstance(value, bool):
            self.sheet.write_boolean(row, column, value)
        elif isinstance(value, (int, float)):
            self.sheet.write_number(row, column, value, fmt)
        elif isinstance(value, (datetime, date, time)):
            self.sheet.write_datetime(row, column, value, fmt)
        else:
            text = str(value)
            if text.startswith(_FORMULA_PREFIXES):
                fmt = self.formats["quote"]
            self.sheet.write_string(row, column, text, fmt)

    def row(self, row, values, number_formats=None):
        number_formats = number_formats or {}
        for column, value in enumerate(values):
            self.write(row, column, value, number_formats.get(column))

    def header(self, row, titles):
        for column, title in enumerate(titles):
            self.sheet.write_string(row, column, title, self.formats["header"])

    def finish_table(self, header_row, columns, last_row, widths):
        self.sheet.freeze_panes(header_row + 1, 0)
        self.sheet.autofilter(header_row, 0, max(header_row, last_row), columns - 1)
        for column, width in enumerate(widths):
            self.sheet.set_column(column, column, width)


def _formats(workbook):
    return {
        "header": workbook.add_format({
            "bold": True, "font_color": "#FFFFFF", "bg_color": "#305496",
            "align": "center", "valign": "vcenter", "text_wrap": True,
        }),
        "title": workbook.add_format({"bold": True, "font_size": 13}),
        "bold": workbook.add_format({"bold": True}),
        "quote": workbook.add_format({"quote_prefix": True}),
        DATE_FORMAT: workbook.add_format({"num_format": DATE_FORMAT}),
        TIME_FORMAT: workbook.add_format({"num_format": TIME_FORMAT}),
        DATETIME_FORMAT: workbook.add_format({"num_format": DATETIME_FORMAT, "align": "left"}),
        "percent": workbook.add_format({"num_format": "0.0%"}),
    }


def _attendance_sheet(writer, records):
    headers = ["STT", "Ngày", "Giờ", "Mã người", "Họ tên", "ID vân tay",
               "Độ giống khuôn mặt", "Confidence vân tay", "Liveness",
               "Trạng thái", "Mã phiên"]
    writer.header(0, headers)
    number_formats = {1: DATE_FORMAT, 2: TIME_FORMAT, 6: "percent"}
    for index, record in enumerate(records, start=1):
        stamp = parse_stored_datetime(record["recorded_at"])
        writer.row(index, [
            index,
            stamp.date() if stamp else None,
            stamp.time() if stamp else _text(record["recorded_at"]),
            _text(record["person_id"]),
            _text(record.get("display_name") or record["person_id"]),
            record["fingerprint_id"],
            record["face_similarity"],
            record["fingerprint_confidence"],
            _text(record["liveness_status"]) or "Không có (bản ghi cũ)",
            status_label(record["status"]),
            _text(record["face_session_id"]),
        ], number_formats)
    writer.finish_table(0, len(headers), len(records),
                        [6, 12, 10, 14, 22, 11, 12, 12, 18, 24, 34])


def _summary_sheet(writer, day_rows, totals, work_start):
    headers = ["Mã người", "Họ tên", "Ngày", "Giờ vào (lượt đầu)",
               "Giờ ra (lượt cuối)", "Số lượt"]
    if work_start is not None:
        headers.append(f"Đi muộn (sau {work_start.strftime('%H:%M')})")
    writer.header(0, headers)
    number_formats = {2: DATE_FORMAT, 3: TIME_FORMAT, 4: TIME_FORMAT}
    row = 0
    for row, entry in enumerate(day_rows, start=1):
        values = [_text(entry["person_id"]), _text(entry["display_name"]),
                  entry["day"], entry["first"], entry["last"], entry["count"]]
        if work_start is not None:
            values.append("Có" if entry["late"] else None)
        writer.row(row, values, number_formats)
    writer.finish_table(0, len(headers), row, [14, 22, 14, 18, 18, 10, 18])

    row += 2
    writer.sheet.write_string(row, 0, "Tổng theo người", writer.formats["title"])
    row += 1
    total_headers = ["Mã người", "Họ tên", "Số ngày có mặt", "Tổng số lượt"]
    if work_start is not None:
        total_headers.append("Số ngày đi muộn")
    writer.header(row, total_headers)
    for total in totals:
        row += 1
        values = [_text(total["person_id"]), _text(total["display_name"]),
                  total["days"], total["count"]]
        if work_start is not None:
            values.append(total["late_days"])
        writer.row(row, values)


def _events_sheet(writer, events):
    headers = ["STT", "Thời điểm nhận", "Thiết bị", "ID vân tay", "Confidence",
               "Người (theo vân tay, gán hiện tại)", "Quyết định", "Mã bản ghi điểm danh"]
    writer.header(0, headers)
    number_formats = {1: DATETIME_FORMAT}
    for index, event in enumerate(events, start=1):
        stamp = parse_stored_datetime(event["received_at"])
        writer.row(index, [
            index,
            stamp if stamp else _text(event["received_at"]),
            _text(event["device_id"]) or "legacy",
            event["fingerprint_id"],
            event["confidence"],
            _text(event["person_id"]),
            status_label(event["decision_status"]),
            event["attendance_record_id"],
        ], number_formats)
    writer.finish_table(0, len(headers), len(events), [6, 20, 16, 11, 11, 22, 34, 14])


def _info_sheet(writer, request, records, events, work_start, app_version, now):
    writer.sheet.write_string(0, 0, "Báo cáo chấm công", writer.formats["title"])
    rows = [
        ("Từ ngày", request.date_from, DATE_FORMAT),
        ("Đến ngày", request.date_to, DATE_FORMAT),
        ("Người", _text(request.person_id) or "Tất cả", None),
        ("Giờ vào ca (đi muộn)",
         work_start.strftime("%H:%M") if work_start else "Không cấu hình", None),
        ("Thời điểm xuất", now, DATETIME_FORMAT),
        ("Số bản ghi điểm danh", len(records), None),
        ("Số sự kiện vân tay", len(events) if request.include_events else "Không xuất", None),
        ("Phiên bản ứng dụng", app_version or "unknown", None),
        ("Múi giờ", "Giờ Việt Nam (UTC+7), theo đồng hồ Raspberry Pi", None),
    ]
    for offset, (label, value, number_format) in enumerate(rows, start=2):
        writer.sheet.write_string(offset, 0, label, writer.formats["bold"])
        writer.write(offset, 1, value, number_format)

    row = len(rows) + 3
    writer.sheet.write_string(row, 0, "Ý nghĩa trạng thái", writer.formats["title"])
    for code, label in STATUS_LABELS.items():
        if code == "matched":
            continue
        row += 1
        writer.row(row, [code, label])
    writer.sheet.set_column(0, 0, 30)
    writer.sheet.set_column(1, 1, 48)


def build_attendance_workbook(db_path, request, work_start=None,
                              app_version=None, now=None):
    """Return (xlsx_bytes, stats) for one export request."""
    now = (now or datetime.now()).replace(microsecond=0)
    connection = open_readonly(db_path)
    try:
        records = fetch_attendance(connection, request)
        events = fetch_fingerprint_events(connection, request) if request.include_events else []
    finally:
        connection.close()

    day_rows, totals = summarize_attendance(records, work_start)

    buffer = BytesIO()
    # in_memory: no temporary files on the SD card.
    workbook = xlsxwriter.Workbook(buffer, {"in_memory": True})
    formats = _formats(workbook)
    _attendance_sheet(_SheetWriter(workbook, "Chấm công", formats), records)
    _summary_sheet(_SheetWriter(workbook, "Tổng hợp", formats), day_rows, totals, work_start)
    if request.include_events:
        _events_sheet(_SheetWriter(workbook, "Sự kiện vân tay", formats), events)
    _info_sheet(_SheetWriter(workbook, "Thông tin", formats), request, records, events,
                work_start, app_version, now)
    workbook.close()

    stats = {"records": len(records), "events": len(events), "people": len(totals)}
    return buffer.getvalue(), stats


def parse_work_start(text):
    """'08:00' -> time(8, 0); empty -> None. Raise ValueError if malformed."""
    text = (text or "").strip()
    if not text:
        return None
    try:
        return time.fromisoformat(text)
    except ValueError:
        raise ValueError(f"WORK_START phải có dạng HH:MM, nhận được {text!r}") from None
