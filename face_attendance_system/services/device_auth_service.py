"""ESP32 request authentication (Plan sections 4.1-4.2).

Every request to /api/log carries:
  X-Device-ID   device id registered in the device registry
  X-Timestamp   Unix epoch seconds (ESP32 synced with NTP)
  X-Sequence    monotonic counter, starts at 1 after every boot
  X-Boot-ID     UUIDv4 generated from the ESP32 hardware RNG at boot
  X-Signature   hex HMAC-SHA256(device_secret, StringToSign)

StringToSign = device_id \\n timestamp \\n sequence \\n boot_id \\n raw_body

This module only checks format, freshness and signature (no database).
Replay protection by boot id / sequence happens inside the SQLite
transaction (services/attendance_service.py).
"""

from dataclasses import dataclass
import hashlib
import hmac
import json
import os
import re
import time
import uuid
from pathlib import Path

DEVICE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SIGNATURE_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
MIN_SECRET_LENGTH = 32
MAX_SEQUENCE = 2 ** 53


class DeviceAuthError(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class DeviceRequest:
    device_id: str
    timestamp: int
    sequence: int
    boot_id: str


def load_device_registry(secrets_file=None, env_secrets=None, environ=None):
    """{device_id: {"active_secret", "previous_secret", "status"}}.

    The JSON file is read first; environment variables override it.
    Devices without a valid active secret are left out (fail-closed).
    """
    environ = os.environ if environ is None else environ
    registry = {}

    if secrets_file is not None and Path(secrets_file).is_file():
        with Path(secrets_file).open(encoding="utf-8") as file:
            data = json.load(file)
        for device_id, item in data.items():
            registry[device_id] = {
                "active_secret": item.get("active_secret"),
                "previous_secret": item.get("previous_secret"),
                "status": item.get("status", "active"),
            }

    for device_id, (active_var, previous_var) in (env_secrets or {}).items():
        entry = registry.setdefault(
            device_id,
            {"active_secret": None, "previous_secret": None, "status": "active"},
        )
        if environ.get(active_var):
            entry["active_secret"] = environ[active_var]
        if environ.get(previous_var):
            entry["previous_secret"] = environ[previous_var]

    valid = {}
    for device_id, entry in registry.items():
        active = entry.get("active_secret")
        if not DEVICE_ID_PATTERN.match(device_id):
            continue
        if not active or len(active) < MIN_SECRET_LENGTH:
            continue
        previous = entry.get("previous_secret")
        if previous and len(previous) < MIN_SECRET_LENGTH:
            previous = None
        valid[device_id] = {
            "active_secret": active,
            "previous_secret": previous,
            "status": entry.get("status", "active"),
        }
    return valid


def string_to_sign(device_id, timestamp, sequence, boot_id, raw_body):
    header = f"{device_id}\n{timestamp}\n{sequence}\n{boot_id}\n".encode("utf-8")
    return header + raw_body


def sign(secret, device_id, timestamp, sequence, boot_id, raw_body):
    message = string_to_sign(device_id, timestamp, sequence, boot_id, raw_body)
    return hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()


def _parse_int(value, name, minimum, maximum):
    if value is None or not re.fullmatch(r"\d{1,16}", value):
        raise DeviceAuthError(f"invalid_{name}")
    number = int(value)
    if not minimum <= number <= maximum:
        raise DeviceAuthError(f"invalid_{name}")
    return number


def authenticate_request(headers, raw_body, registry, tolerance_seconds, now=None):
    """Validate headers + HMAC. Returns DeviceRequest or raises DeviceAuthError."""
    now = time.time() if now is None else now

    device_id = headers.get("X-Device-ID")
    if not device_id or not DEVICE_ID_PATTERN.match(device_id):
        raise DeviceAuthError("invalid_device_id")

    timestamp = _parse_int(headers.get("X-Timestamp"), "timestamp", 1, 2 ** 40)
    sequence = _parse_int(headers.get("X-Sequence"), "sequence", 1, MAX_SEQUENCE)

    boot_header = headers.get("X-Boot-ID") or ""
    try:
        boot_id = str(uuid.UUID(boot_header))
    except ValueError:
        raise DeviceAuthError("invalid_boot_id") from None
    if boot_header.lower() != boot_id:
        raise DeviceAuthError("invalid_boot_id")  # must be canonical form

    signature = headers.get("X-Signature") or ""
    if not SIGNATURE_PATTERN.match(signature):
        raise DeviceAuthError("invalid_signature_format")

    if abs(now - timestamp) > tolerance_seconds:
        raise DeviceAuthError("timestamp_out_of_window")

    device = registry.get(device_id)
    if device is None or device.get("status") != "active":
        raise DeviceAuthError("unknown_device")

    signature = signature.lower()
    for secret in (device["active_secret"], device.get("previous_secret")):
        if secret and hmac.compare_digest(
            sign(secret, device_id, timestamp, sequence, boot_id, raw_body),
            signature,
        ):
            return DeviceRequest(device_id, timestamp, sequence, boot_id)

    raise DeviceAuthError("bad_signature")
