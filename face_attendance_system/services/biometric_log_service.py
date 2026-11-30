"""Structured JSONL event log for biometric test sessions.

One file per app run: logs/biometric_<YYYYmmdd_HHMMSS>.jsonl
Each line: {"t": unix_time, "event": "...", ...fields}

Events written by the app:
  start         configuration snapshot
  faces         number of detected faces changed
  liveness      liveness status / blink count / eyes open-closed changed
  recognition   one recognition call (raw + stable result, liveness status)
  identity_reset identity cleared (reason)
  perf          periodic FPS and stage latencies
  api_log       decision of /api/log (fingerprint 2FA)

Summarize with: ./.venv/bin/python tools/analyze_biometric_log.py
"""

import json
import logging
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

LOG_FILE_PATTERN = "biometric_*.jsonl"


def prune_logs(log_dir, retention_days=None, max_bytes=None, now=None):
    """Delete old biometric logs; return the removed paths (Plan 6.3).

    Removes files older than ``retention_days``, then the oldest files
    until the total size is at most ``max_bytes``. ``None`` or a value
    <= 0 disables a limit. Run before the new log file is created.
    """
    log_dir = Path(log_dir)
    if not log_dir.is_dir():
        return []

    now = time.time() if now is None else now
    files = []
    for path in log_dir.glob(LOG_FILE_PATTERN):
        try:
            stat = path.stat()
        except OSError:
            continue
        files.append((stat.st_mtime, stat.st_size, path))
    files.sort()  # oldest first

    doomed = set()
    if retention_days and retention_days > 0:
        cutoff = now - retention_days * 86400
        doomed.update(path for mtime, _, path in files if mtime < cutoff)

    if max_bytes and max_bytes > 0:
        total = sum(size for _, size, path in files if path not in doomed)
        for _, size, path in files:
            if total <= max_bytes:
                break
            if path not in doomed:
                doomed.add(path)
                total -= size

    removed = []
    for _, _, path in files:
        if path in doomed:
            try:
                path.unlink()
                removed.append(path)
            except OSError as error:
                logger.warning("Could not delete old log %s: %s", path, error)
    return removed


class BiometricEventLogger:
    def __init__(self, log_dir, enabled=True, retention_days=None, max_bytes=None):
        self.enabled = enabled
        self.path = None
        self._file = None
        self._lock = threading.Lock()

        if not enabled:
            return

        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        removed = prune_logs(log_dir, retention_days, max_bytes)
        if removed:
            logger.info("Removed %d old biometric log file(s)", len(removed))
        self.path = log_dir / f"biometric_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
        self._file = self.path.open("a", encoding="utf-8", buffering=1)

    def log(self, event, **fields):
        if not self.enabled or self._file is None:
            return

        record = {"t": round(time.time(), 3), "event": event}
        record.update(fields)

        # Logging must never break frame processing or an API response.
        try:
            line = json.dumps(record, ensure_ascii=False, default=_to_jsonable)
            with self._lock:
                if self._file is not None:
                    self._file.write(line + "\n")
        except Exception as error:
            logger.warning("Biometric log write failed (%s): %s", event, error)

    def close(self):
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None


def _to_jsonable(value):
    # numpy arrays and scalars both expose tolist(); arrays fail on item().
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


class NullLogger:
    enabled = False
    path = None

    def log(self, event, **fields):
        pass

    def close(self):
        pass
