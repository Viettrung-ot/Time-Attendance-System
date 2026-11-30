"""Process-wide logging configuration (Plan 6.3).

Logs go to stdout. Under systemd, journald stores them (with its own
timestamps): ``journalctl -u face-attendance -f``. Run by hand, each line
carries a timestamp.
"""

import logging
import os
import signal
import sys

LOG_FORMAT_SYSTEMD = "%(levelname)s %(name)s: %(message)s"
LOG_FORMAT_CONSOLE = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def running_under_systemd():
    # systemd sets INVOCATION_ID for every service it starts.
    return bool(os.environ.get("INVOCATION_ID"))


def configure_logging(level=None):
    level_name = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    log_format = LOG_FORMAT_SYSTEMD if running_under_systemd() else LOG_FORMAT_CONSOLE

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(log_format, datefmt="%Y-%m-%d %H:%M:%S"))

    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(getattr(logging, level_name, logging.INFO))

    # One line per HTTP request (MJPEG stream, dashboard polling every
    # second) would flood the journal; /api/log decisions are logged
    # separately by routes.stream_routes.
    logging.getLogger("werkzeug").setLevel(logging.WARNING)


def install_sigterm_handler():
    """Turn SIGTERM (systemctl stop/restart) into SystemExit.

    Python's default SIGTERM action ends the process without running
    ``finally`` blocks, so the camera would not be released.
    """

    def _handle(signum, frame):
        logging.getLogger("app").info("SIGTERM received, shutting down")
        raise SystemExit(0)

    return signal.signal(signal.SIGTERM, _handle)
