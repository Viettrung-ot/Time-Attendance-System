"""Step 10 (Plan Mục 9): Excel export."""

import sqlite3
import tempfile
import time as time_module
import unittest
from datetime import date, datetime, time
from io import BytesIO
from pathlib import Path

from flask import Flask
from openpyxl import load_workbook

from routes.stream_routes import register_routes
from services.attendance_service import AttendanceService
from services.export_service import (
    MAX_RANGE_DAYS,
    XLSX_MIME,
    build_attendance_workbook,
    export_filename,
    parse_export_request,
    parse_work_start,
)

TODAY = date(2026, 12, 5)
INJECTION = '=HYPERLINK("http://evil.example","x")'


class FakeFrameProcessor:
    def health(self):
        return {"running": True, "last_error": None, "last_liveness": None}


class ParseRequestTests(unittest.TestCase):
    def test_defaults_to_current_month(self):
        request = parse_export_request(today=TODAY)
        self.assertEqual(request.date_from, date(2026, 12, 1))
        self.assertEqual(request.date_to, TODAY)
        self.assertIsNone(request.person_id)
        self.assertFalse(request.include_events)

    def test_invalid_inputs(self):
        for args in (("2026-13-01", "2026-12-01"), ("05/12/2026", None),
                     ("2026-12-05", "2026-12-01")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                parse_export_request(*args, today=TODAY)

    def test_range_limit(self):
        parse_export_request("2025-12-05", "2026-12-05", today=TODAY)  # 366 days
        with self.assertRaises(ValueError):
            parse_export_request("2025-12-04", "2026-12-05", today=TODAY)
        self.assertEqual(MAX_RANGE_DAYS, 366)

    def test_include_events_flag(self):
        for value, expected in (("1", True), ("true", True), ("on", True),
                                ("0", False), ("", False), (None, False)):
            with self.subTest(value=value):
                request = parse_export_request(include_events=value, today=TODAY)
                self.assertEqual(request.include_events, expected)

    def test_filename_is_safe(self):
        request = parse_export_request("2026-11-01", "2026-11-30", "../a b", today=TODAY)
        self.assertEqual(export_filename(request), "cham_cong_2026-11-01_2026-11-30_.._a_b.xlsx"
                         .replace("..", "__"))

    def test_work_start(self):
        self.assertEqual(parse_work_start("08:00"), time(8, 0))
        self.assertIsNone(parse_work_start(""))
        with self.assertRaises(ValueError):
            parse_work_start("8h")


class ExportDatabaseTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "attendance.sqlite3"
        self.attendance = AttendanceService(self.db_path, {1: "trung", 2: "an"})
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                "UPDATE persons SET display_name = ? WHERE person_id = 'an'", (INJECTION,)
            )
            rows = [
                ("trung", 1, 0.91, 149, "2026-11-30T07:55:00", "PASSED", "s1"),
                ("trung", 1, 0.88, 120, "2026-11-30T17:30:00", "PASSED", "s2"),
                ("an", 2, 0.80, 100, "2026-11-30T08:15:00", "PASSED", "s3"),
                ("trung", 1, 0.85, 110, "2026-12-01T08:30:00", "PASSED", "s4"),
                ("trung", 1, 0.84, 110, "2026-12-01T23:59:59", "PASSED", "s5"),
                ("trung", 1, 0.83, 110, "2026-12-02T00:00:00", "PASSED", "s6"),
            ]
            connection.executemany(
                """INSERT INTO attendance_records (person_id, fingerprint_id,
                   face_similarity, fingerprint_confidence, recorded_at, status,
                   liveness_status, face_session_id)
                   VALUES (?, ?, ?, ?, ?, 'matched', ?, ?)""",
                rows,
            )
            connection.executemany(
                """INSERT INTO fingerprint_events (fingerprint_id, confidence,
                   received_at, raw_status, device_id, event_id, decision_status,
                   response_payload)
                   VALUES (?, ?, ?, 'ok', 'esp32-as608-01', ?, ?, '{}')""",
                [
                    (1, 149, "2026-11-30T07:55:00", "e1", "attendance_recorded"),
                    (0, 0, "2026-11-30T09:00:00", "e2", "fingerprint_no_match"),
                    (2, 90, "2026-12-01T10:00:00", "e3", "face_mismatch"),
                ],
            )

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, date_from="2026-11-30", date_to="2026-12-01", person=None,
              events=None, work_start=None):
        request = parse_export_request(date_from, date_to, person, events, today=TODAY)
        content, stats = build_attendance_workbook(
            self.db_path, request, work_start=work_start, app_version="abc123",
            now=datetime(2026, 12, 5, 15, 0, 0),
        )
        return load_workbook(BytesIO(content)), stats


class WorkbookTests(ExportDatabaseTestCase):
    def test_sheets_and_headers(self):
        workbook, _ = self.build()
        self.assertEqual(workbook.sheetnames, ["Chấm công", "Tổng hợp", "Thông tin"])
        header = [cell.value for cell in workbook["Chấm công"][1]]
        self.assertEqual(header[:5], ["STT", "Ngày", "Giờ", "Mã người", "Họ tên"])
        self.assertEqual(workbook["Chấm công"].freeze_panes, "A2")

    def test_range_is_inclusive_of_whole_last_day(self):
        workbook, stats = self.build()
        # 2026-12-01T23:59:59 included, 2026-12-02T00:00:00 excluded.
        self.assertEqual(stats["records"], 5)
        self.assertEqual(workbook["Chấm công"].max_row, 6)

    def test_dates_and_times_are_real_excel_values(self):
        workbook, _ = self.build()
        sheet = workbook["Chấm công"]
        self.assertIsInstance(sheet["B2"].value, datetime)
        self.assertEqual(sheet["B2"].number_format, "dd/mm/yyyy")
        self.assertIsInstance(sheet["C2"].value, time)
        self.assertEqual(sheet["C2"].value, time(7, 55))
        self.assertEqual(sheet["G2"].number_format, "0.0%")

    def test_person_filter(self):
        workbook, stats = self.build(person="an")
        self.assertEqual(stats["records"], 1)
        self.assertEqual(workbook["Chấm công"]["D2"].value, "an")

    def test_empty_range_has_headers_only(self):
        workbook, stats = self.build("2026-01-01", "2026-01-31")
        self.assertEqual(stats["records"], 0)
        self.assertEqual(workbook["Chấm công"].max_row, 1)

    def test_text_is_never_a_formula(self):
        workbook, _ = self.build(person="an")
        cell = workbook["Chấm công"]["E2"]
        self.assertEqual(cell.value, INJECTION)
        self.assertEqual(cell.data_type, "s")  # text, not a formula
        self.assertTrue(cell.quotePrefix)

    def test_summary_first_last_and_late(self):
        workbook, _ = self.build(work_start=time(8, 0))
        rows = [row for row in workbook["Tổng hợp"].iter_rows(min_row=2, values_only=True)]
        by_key = {(row[0], row[2].date()): row for row in rows if row[0] in ("trung", "an")
                  and isinstance(row[2], datetime)}
        trung_30 = by_key[("trung", date(2026, 11, 30))]
        self.assertEqual(trung_30[3:7], (time(7, 55), time(17, 30), 2, None))
        self.assertEqual(by_key[("an", date(2026, 11, 30))][6], "Có")
        self.assertEqual(by_key[("trung", date(2026, 12, 1))][6], "Có")

        totals = {row[0]: row for row in rows if isinstance(row[2], int)}
        self.assertEqual(totals["trung"][2:5], (2, 4, 1))  # days, records, late days

    def test_events_sheet_only_when_requested(self):
        workbook, stats = self.build(events="1")
        self.assertIn("Sự kiện vân tay", workbook.sheetnames)
        self.assertEqual(stats["events"], 3)
        decisions = [row[6] for row in workbook["Sự kiện vân tay"].iter_rows(
            min_row=2, values_only=True)]
        self.assertEqual(decisions, ["Điểm danh thành công", "Vân tay không khớp",
                                     "Mặt không khớp vân tay"])

    def test_no_sensitive_columns(self):
        workbook, _ = self.build(events="1")
        headers = " ".join(str(cell.value) for sheet in workbook for cell in sheet[1])
        for forbidden in ("boot", "payload", "signature", "secret", "embedding"):
            self.assertNotIn(forbidden, headers.lower())

    def test_info_sheet(self):
        workbook, _ = self.build()
        values = {row[0]: row[1] for row in workbook["Thông tin"].iter_rows(values_only=True)}
        self.assertEqual(values["Số bản ghi điểm danh"], 5)
        self.assertEqual(values["Phiên bản ứng dụng"], "abc123")

    def test_ten_thousand_records_export_quickly(self):
        with sqlite3.connect(self.db_path) as connection:
            connection.executemany(
                """INSERT INTO attendance_records (person_id, fingerprint_id,
                   face_similarity, fingerprint_confidence, recorded_at, status,
                   liveness_status, face_session_id)
                   VALUES ('trung', 1, 0.9, 120, ?, 'matched', 'PASSED', 'x')""",
                [(f"2026-10-{1 + i % 28:02d}T{8 + i % 10:02d}:{i % 60:02d}:00",)
                 for i in range(10_000)],
            )
        request = parse_export_request("2026-10-01", "2026-10-31", today=TODAY)
        started = time_module.perf_counter()
        _, stats = build_attendance_workbook(self.db_path, request)
        elapsed = time_module.perf_counter() - started
        self.assertEqual(stats["records"], 10_000)
        # Plan target is <= 3 s on the Pi 4; the margin keeps the test stable.
        self.assertLess(elapsed, 10.0, f"export took {elapsed:.1f} s")


class ExportApiTests(ExportDatabaseTestCase):
    def setUp(self):
        super().setUp()
        app = Flask(__name__)
        register_routes(app, FakeFrameProcessor(), self.attendance, None)
        self.client = app.test_client()

    def test_download(self):
        response = self.client.get(
            "/api/export/attendance.xlsx?from=2026-11-30&to=2026-12-01&include_events=1"
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, XLSX_MIME)
        self.assertIn('filename="cham_cong_2026-11-30_2026-12-01.xlsx"',
                      response.headers["Content-Disposition"])
        workbook = load_workbook(BytesIO(response.data))
        self.assertEqual(workbook["Chấm công"].max_row, 6)
        self.assertIn("Sự kiện vân tay", workbook.sheetnames)

    def test_bad_parameters(self):
        for query in ("from=2026-12-05&to=2026-12-01", "from=abc", "from=2020-01-01&to=2026-12-01"):
            with self.subTest(query=query):
                response = self.client.get(f"/api/export/attendance.xlsx?{query}")
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.get_json()["error"], "invalid_request")

    def test_persons(self):
        response = self.client.get("/api/persons")
        self.assertEqual([p["person_id"] for p in response.get_json()], ["an", "trung"])


if __name__ == "__main__":
    unittest.main()
