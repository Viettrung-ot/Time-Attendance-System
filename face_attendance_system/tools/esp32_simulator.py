"""ESP32 fingerprint device simulator (HMAC protocol of Plan section 4).

  init   create device_secrets.json with a new random secret (once) and
         print the values to flash into the ESP32 firmware
  send   send one signed fingerprint event to the running app

Examples:
  ./.venv/bin/python tools/esp32_simulator.py init                           # real ESP32
  ./.venv/bin/python tools/esp32_simulator.py init --device esp32-simulator  # test device
  ./.venv/bin/python tools/esp32_simulator.py send --id 1
  ./.venv/bin/python tools/esp32_simulator.py send --id 1 --repeat-event   # idempotent retry
  ./.venv/bin/python tools/esp32_simulator.py send --id 1 --replay        # same sequence -> 401

The simulator keeps its boot id and sequence counter in
logs/esp32_simulator_state.json; --reboot starts a new boot id.

"send" uses its own device id (esp32-simulator). The server only accepts the
newest boot id of a device, so sending as esp32-as608-01 makes the server
reject the real ESP32 (401 stale_boot_id) until it is reset; that needs
--force-real-device. Events are written to the database of the target server.
"""

import argparse
import json
import secrets
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import DEVICE_ENV_SECRETS, DEVICE_SECRETS_FILE, PORT
from services.device_auth_service import load_device_registry, sign

DEFAULT_DEVICE = "esp32-as608-01"
SIMULATOR_DEVICE = "esp32-simulator"
STATE_PATH = PROJECT_ROOT / "logs" / "esp32_simulator_state.json"


def cmd_init(args):
    path = Path(DEVICE_SECRETS_FILE)
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if args.device in data and not args.rotate:
        print(f"{path} already has a secret for {args.device} (use --rotate to replace it)")
    else:
        previous = data.get(args.device, {}).get("active_secret") if args.rotate else None
        data[args.device] = {
            "active_secret": secrets.token_hex(32),
            "previous_secret": previous,
            "status": "active",
        }
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        path.chmod(0o600)
        print(f"Wrote {path} (permissions 600)")
    print("\nFlash these values into the ESP32 firmware:")
    print(f'  DEVICE_ID     = "{args.device}"')
    print(f'  DEVICE_SECRET = "{data[args.device]["active_secret"]}"')
    print("Restart app.py so it loads the new secret.")


def load_state():
    if STATE_PATH.is_file():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {}


def save_state(state):
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def cmd_send(args):
    if args.device == DEFAULT_DEVICE and not args.force_real_device:
        raise SystemExit(
            f"Refusing to send as {DEFAULT_DEVICE}: the real ESP32 would get 401 "
            "stale_boot_id until it is reset. Use the default device "
            f"({SIMULATOR_DEVICE}) or add --force-real-device."
        )
    registry = load_device_registry(DEVICE_SECRETS_FILE, DEVICE_ENV_SECRETS)
    device = registry.get(args.device)
    if device is None:
        raise SystemExit(
            f"No secret for {args.device}. Run: tools/esp32_simulator.py init "
            f"--device {args.device}, then restart the server."
        )

    state = load_state()
    if args.reboot or "boot_id" not in state:
        state = {"boot_id": str(uuid.uuid4()), "sequence": 0, "last_event_id": None}
    if not args.replay:
        state["sequence"] += 1
    if args.repeat_event and state.get("last_event_id"):
        event_id = state["last_event_id"]
    else:
        event_id = f"{state['boot_id'][:8]}-{state['sequence']}"
    state["last_event_id"] = event_id
    save_state(state)

    body = json.dumps(
        {
            "event_id": event_id,
            "id": args.id,
            "confidence": args.confidence,
            "time": time.strftime("%H:%M:%S"),
            "date": time.strftime("%Y-%m-%d"),
        },
        separators=(",", ":"),
    ).encode("utf-8")
    timestamp = int(time.time()) + args.clock_offset
    sequence = max(1, state["sequence"])
    headers = {
        "Content-Type": "application/json",
        "X-Device-ID": args.device,
        "X-Timestamp": str(timestamp),
        "X-Sequence": str(sequence),
        "X-Boot-ID": state["boot_id"],
        "X-Signature": sign(
            device["active_secret"], args.device, timestamp, sequence, state["boot_id"], body
        ),
    }
    request = urllib.request.Request(args.url, data=body, headers=headers, method="POST")
    print(f"POST {args.url} seq={sequence} boot={state['boot_id'][:8]} event={event_id}")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            replay = response.headers.get("X-Idempotent-Replay")
            print(f"HTTP {response.status}" + (" (idempotent replay)" if replay else ""))
            print(json.dumps(json.loads(response.read()), indent=2, ensure_ascii=False))
    except urllib.error.HTTPError as error:
        print(f"HTTP {error.code}")
        print(error.read().decode("utf-8", "replace"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init")
    init.add_argument("--device", default=DEFAULT_DEVICE)
    init.add_argument("--rotate", action="store_true", help="new secret, keep the old one as previous")
    init.set_defaults(func=cmd_init)

    send = sub.add_parser("send")
    send.add_argument("--device", default=SIMULATOR_DEVICE)
    send.add_argument("--force-real-device", action="store_true",
                      help=f"allow --device {DEFAULT_DEVICE} (locks out the real ESP32 until reset)")
    send.add_argument("--url", default=f"http://127.0.0.1:{PORT}/api/log")
    send.add_argument("--id", type=int, required=True, help="fingerprint id (0 = no match)")
    send.add_argument("--confidence", type=int, default=100)
    send.add_argument("--reboot", action="store_true", help="simulate an ESP32 reboot")
    send.add_argument("--replay", action="store_true", help="reuse the previous sequence")
    send.add_argument("--repeat-event", action="store_true", help="retry the previous event_id")
    send.add_argument("--clock-offset", type=int, default=0, help="seconds added to the timestamp")
    send.set_defaults(func=cmd_send)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
