import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from services.biometric_log_service import BiometricEventLogger, NullLogger
from tools.analyze_biometric_log import (
    liveness_attempts,
    load_events,
    passed_windows,
    summarize,
)


def ev(t, event, **fields):
    return {"t": t, "event": event, **fields}


SAMPLE = [
    ev(0.0, "start", recognition_threshold=0.65),
    ev(0.5, "faces", count=1, faces=[]),
    ev(0.6, "liveness", status="WAITING", blink_count=0, blink_target=0),
    ev(1.0, "liveness", status="CHALLENGE", blink_count=0, blink_target=2),
    ev(1.5, "liveness", status="CHALLENGE", blink_count=1, blink_target=2),
    ev(2.5, "liveness", status="PASSED", blink_count=2, blink_target=2),
    ev(2.7, "recognition", raw_person="trung", similarity=0.86, raw_matched=True,
       stable_person="unknown", stable_matched=False, ms=30.0),
    ev(3.1, "recognition", raw_person="trung", similarity=0.84, raw_matched=True,
       stable_person="trung", stable_matched=True, ms=31.0),
    ev(5.5, "liveness", status="WAITING", blink_count=0, blink_target=0),
    ev(6.0, "liveness", status="CHALLENGE", blink_count=0, blink_target=1),
    ev(9.0, "liveness", status="NO_FACE", blink_count=0, blink_target=0),
]


class BiometricEventLoggerTests(unittest.TestCase):
    def test_writes_one_json_line_per_event_with_numpy_values(self):
        with tempfile.TemporaryDirectory() as root:
            logger = BiometricEventLogger(root)
            logger.log("recognition", similarity=np.float32(0.5), box=np.array([1, 2]))
            logger.log("stop")
            logger.close()
            logger.log("ignored_after_close")

            events = load_events(logger.path)

        self.assertEqual([e["event"] for e in events], ["recognition", "stop"])
        self.assertAlmostEqual(events[0]["similarity"], 0.5)
        self.assertEqual(events[0]["box"], [1, 2])

    def test_disabled_logger_creates_no_file(self):
        with tempfile.TemporaryDirectory() as root:
            logger = BiometricEventLogger(Path(root) / "logs", enabled=False)
            logger.log("x")
            self.assertIsNone(logger.path)
            self.assertFalse((Path(root) / "logs").exists())
        NullLogger().log("x")


class AnalyzerTests(unittest.TestCase):
    def test_liveness_attempts(self):
        attempts = liveness_attempts(SAMPLE)
        self.assertEqual([a["result"] for a in attempts], ["PASSED", "FAILED->NO_FACE"])
        self.assertAlmostEqual(attempts[0]["end"] - attempts[0]["start"], 1.5)
        self.assertEqual(attempts[0]["target"], 2)

    def test_passed_windows(self):
        self.assertEqual(passed_windows(SAMPLE), [(2.5, 5.5, "WAITING")])

    def test_summary_runs_on_sample_log(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "biometric_test.jsonl"
            path.write_text("\n".join(json.dumps(e) for e in SAMPLE) + "\n")
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                summarize(load_events(path), path)
        text = output.getvalue()
        self.assertIn("passed 1/2", text)
        self.assertIn("first stable match after 0.60s", text)


if __name__ == "__main__":
    unittest.main()
