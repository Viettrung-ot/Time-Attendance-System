"""Plan 8.4.6: measurement tools (log analyzer percentiles, resource monitor)."""

import csv
import tempfile
import unittest
from pathlib import Path

from tools.analyze_biometric_log import (
    describe,
    liveness_resets,
    percentile,
    write_csv_tables,
)
from tools.resource_monitor import slope_per_hour, summarize_rows


def ev(t, event, **fields):
    return {"t": t, "event": event, **fields}


class PercentileTests(unittest.TestCase):
    def test_percentiles(self):
        values = list(range(1, 101))  # 1..100
        self.assertEqual(percentile(values, 50), 51)
        self.assertEqual(percentile(values, 95), 95)
        self.assertEqual(percentile(values, 99), 99)
        self.assertEqual(percentile([7], 99), 7)

    def test_describe_ignores_none(self):
        d = describe([None, 10.0, 20.0, 30.0])
        self.assertEqual((d["n"], d["min"], d["median"], d["max"]), (3, 10.0, 20.0, 30.0))
        self.assertEqual(describe([None]), {"n": 0})


class ResetAnalysisTests(unittest.TestCase):
    EVENTS = [
        ev(0.0, "start"),
        ev(1.0, "perf", fps=7.0, detector_ms=300.0, liveness_ms=40.0, recognition_ms=80.0),
        ev(2.0, "identity_reset", reason="liveness_session_reset",
           liveness_reason="iou_jump", iou=0.23, passed_for_s=1.03, session_person="trung"),
        ev(3.0, "identity_reset", reason="liveness_no_face", passed_for_s=None),
        ev(4.0, "api_log", http_status=200, status="attendance_recorded", duration_ms=12.5,
           liveness={"status": "PASSED"}),
    ]

    def test_reset_causes(self):
        resets = liveness_resets(self.EVENTS)
        self.assertEqual([r["reason"] for r in resets], ["iou_jump", "liveness_no_face"])
        self.assertEqual(resets[0]["iou"], 0.23)
        self.assertEqual(resets[0]["passed_for_s"], 1.03)

    def test_csv_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            names = write_csv_tables(self.EVENTS, tmp)
            self.assertEqual(names, ["api_log.csv", "liveness_attempts.csv",
                                     "perf.csv", "session_resets.csv"])
            with open(Path(tmp) / "api_log.csv", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(rows[0]["duration_ms"], "12.5")
            self.assertEqual(rows[0]["liveness_status"], "PASSED")


class ResourceSummaryTests(unittest.TestCase):
    def test_slope(self):
        # +10 MB over 1 hour
        self.assertAlmostEqual(slope_per_hour([0, 1800, 3600], [100, 105, 110]), 10.0)
        self.assertIsNone(slope_per_hour([5], [1]))

    def test_summary(self):
        rows = [
            {"t": "0", "pid": "10", "proc_cpu_pct": "", "proc_rss_mb": "500",
             "sys_cpu_pct": "40", "cpu_temp_c": "60", "cpu_freq_mhz": "1800", "undervoltage": "0.0"},
            {"t": "3600", "pid": "10", "proc_cpu_pct": "150", "proc_rss_mb": "520",
             "sys_cpu_pct": "42", "cpu_temp_c": "81", "cpu_freq_mhz": "1500", "undervoltage": "1.0"},
            {"t": "7200", "pid": "11", "proc_cpu_pct": "140", "proc_rss_mb": "540",
             "sys_cpu_pct": "44", "cpu_temp_c": "70", "cpu_freq_mhz": "1800", "undervoltage": "0.0"},
        ]
        summary = summarize_rows(rows)
        self.assertEqual(summary["samples"], 3)
        self.assertEqual(summary["duration_s"], 7200.0)
        self.assertEqual(summary["proc_cpu_pct"]["max"], 150.0)  # blank first sample skipped
        self.assertEqual(summary["rss_mb"]["slope_mb_per_h"], 20.0)  # +20 MB per hour
        self.assertEqual(summary["cpu_temp_c"]["max"], 81.0)
        self.assertEqual(summary["cpu_freq_mhz_min"], 1500.0)
        self.assertTrue(summary["undervoltage_seen"])
        self.assertEqual(summary["process_restarts"], 1)

    def test_empty(self):
        self.assertEqual(summarize_rows([]), {"samples": 0})


if __name__ == "__main__":
    unittest.main()
