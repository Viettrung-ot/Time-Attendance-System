#!/usr/bin/env python3
"""Export the attendance report to Excel without the web app (Plan Mục 9).

Reads data/attendance.sqlite3 read-only, so it is safe while the service runs.

Examples:
  ./.venv/bin/python tools/export_excel.py                          # this month
  ./.venv/bin/python tools/export_excel.py --from 2026-11-01 --to 2026-11-30
  ./.venv/bin/python tools/export_excel.py --person trung --events --out bao_cao.xlsx
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import ATTENDANCE_DB_PATH, WORK_START  # noqa: E402
from services.export_service import (  # noqa: E402
    build_attendance_workbook,
    export_filename,
    parse_export_request,
    parse_work_start,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Xuất bảng chấm công ra Excel (.xlsx)")
    parser.add_argument("--from", dest="date_from", help="YYYY-MM-DD (mặc định: ngày 1 tháng này)")
    parser.add_argument("--to", dest="date_to", help="YYYY-MM-DD (mặc định: hôm nay)")
    parser.add_argument("--person", help="chỉ xuất một person_id")
    parser.add_argument("--events", action="store_true", help="kèm sheet sự kiện vân tay")
    parser.add_argument("--work-start", default=WORK_START,
                        help="giờ vào ca HH:MM để đánh dấu đi muộn (mặc định: WORK_START)")
    parser.add_argument("--db", default=str(ATTENDANCE_DB_PATH), help="đường dẫn database")
    parser.add_argument("--out", help="file kết quả (mặc định: cham_cong_<from>_<to>.xlsx)")
    args = parser.parse_args(argv)

    try:
        request = parse_export_request(args.date_from, args.date_to, args.person,
                                       "1" if args.events else None)
        work_start = parse_work_start(args.work_start)
        content, stats = build_attendance_workbook(args.db, request, work_start=work_start)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))

    out = Path(args.out or export_filename(request))
    out.write_bytes(content)
    print(f"Đã ghi {out} ({stats['records']} bản ghi điểm danh, "
          f"{stats['people']} người, {stats['events']} sự kiện vân tay)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
