"""Step 5b (Plan 6.3): log retention, SIGTERM shutdown, startup warnings."""

import logging
import os
import signal
import tempfile
import time
import unittest
from pathlib import Path

from services.biometric_log_service import BiometricEventLogger, prune_logs
from utils.logging_setup import configure_logging, install_sigterm_handler

DAY = 86400


def make_log(directory, name, size, age_days, now):
    path = Path(directory) / name
    path.write_bytes(b"x" * size)
    mtime = now - age_days * DAY
    os.utime(path, (mtime, mtime))
    return path


class PruneLogsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.now = time.time()

    def tearDown(self):
        self.tmp.cleanup()

    def names(self):
        return sorted(p.name for p in self.dir.iterdir())

    def test_removes_files_older_than_retention(self):
        make_log(self.dir, "biometric_old.jsonl", 10, 20, self.now)
        make_log(self.dir, "biometric_new.jsonl", 10, 1, self.now)
        removed = prune_logs(self.dir, retention_days=14, now=self.now)
        self.assertEqual([p.name for p in removed], ["biometric_old.jsonl"])
        self.assertEqual(self.names(), ["biometric_new.jsonl"])

    def test_size_cap_removes_oldest_first(self):
        make_log(self.dir, "biometric_a.jsonl", 100, 3, self.now)
        make_log(self.dir, "biometric_b.jsonl", 100, 2, self.now)
        make_log(self.dir, "biometric_c.jsonl", 100, 1, self.now)
        prune_logs(self.dir, max_bytes=250, now=self.now)
        self.assertEqual(self.names(), ["biometric_b.jsonl", "biometric_c.jsonl"])

    def test_other_files_are_never_touched(self):
        make_log(self.dir, "notes.txt", 10_000, 100, self.now)
        make_log(self.dir, "biometric_a.jsonl", 10, 100, self.now)
        prune_logs(self.dir, retention_days=1, max_bytes=1, now=self.now)
        self.assertEqual(self.names(), ["notes.txt"])

    def test_zero_or_none_disables_limits(self):
        make_log(self.dir, "biometric_a.jsonl", 100, 365, self.now)
        prune_logs(self.dir, retention_days=0, max_bytes=None, now=self.now)
        prune_logs(self.dir, retention_days=None, max_bytes=0, now=self.now)
        self.assertEqual(self.names(), ["biometric_a.jsonl"])

    def test_missing_directory(self):
        self.assertEqual(prune_logs(self.dir / "missing", 1, 1), [])

    def test_logger_prunes_before_creating_new_file(self):
        make_log(self.dir, "biometric_20200101_000000.jsonl", 10, 30, self.now)
        logger = BiometricEventLogger(self.dir, True, retention_days=14)
        try:
            self.assertEqual(self.names(), [logger.path.name])
        finally:
            logger.close()


class SigtermTests(unittest.TestCase):
    def test_sigterm_raises_system_exit_so_finally_runs(self):
        previous = install_sigterm_handler()
        cleaned_up = []
        try:
            with self.assertRaises(SystemExit):
                try:
                    signal.raise_signal(signal.SIGTERM)
                finally:
                    cleaned_up.append(True)
        finally:
            signal.signal(signal.SIGTERM, previous)
        self.assertEqual(cleaned_up, [True])


class StartupSummaryTests(unittest.TestCase):
    def test_warns_when_liveness_is_disabled(self):
        import app

        class FakeLogger:
            path = None

        with self.assertLogs("app", level="INFO") as captured:
            app.log_startup_summary(None, None, {"esp32-as608-01": object()}, FakeLogger())
        output = "\n".join(captured.output)
        self.assertIn("liveness=OFF", output)
        self.assertIn("WARNING:app:Liveness is disabled", output)
        self.assertIn("esp32-as608-01", output)


class LoggingSetupTests(unittest.TestCase):
    def test_werkzeug_request_lines_are_suppressed(self):
        root = logging.getLogger()
        saved = (root.handlers[:], root.level)
        try:
            configure_logging("INFO")
            self.assertEqual(logging.getLogger("werkzeug").level, logging.WARNING)
            self.assertEqual(root.level, logging.INFO)
        finally:
            root.handlers[:], level = saved
            root.setLevel(level)


if __name__ == "__main__":
    unittest.main()
