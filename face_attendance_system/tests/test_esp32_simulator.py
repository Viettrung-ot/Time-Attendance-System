import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from services.attendance_service import AttendanceService, ReplayError
from services.device_auth_service import DeviceRequest
from tools import esp32_simulator as simulator


class SimulatorDeviceTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        secrets_path = Path(self.dir.name) / "device_secrets.json"
        secrets_path.write_text(json.dumps({
            device: {"active_secret": "0" * 64}
            for device in (simulator.DEFAULT_DEVICE, simulator.SIMULATOR_DEVICE)
        }))
        for name, value in (
            ("DEVICE_SECRETS_FILE", secrets_path),
            ("DEVICE_ENV_SECRETS", {}),
            ("STATE_PATH", Path(self.dir.name) / "state.json"),
        ):
            patcher = mock.patch.object(simulator, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def send(self, *argv):
        """Run "send" without network; return the device id it signed for."""
        response = mock.MagicMock(status=200)
        response.__enter__.return_value = response
        response.headers.get.return_value = None
        response.read.return_value = b"{}"
        with mock.patch.object(
            simulator.urllib.request, "urlopen", return_value=response
        ) as urlopen, mock.patch("builtins.print"):
            simulator.main(["send", "--id", "1", *argv])
        return urlopen.call_args.args[0].get_header("X-device-id")

    def test_default_device_is_not_the_real_esp32(self):
        self.assertEqual(self.send(), simulator.SIMULATOR_DEVICE)

    def test_real_device_needs_the_force_flag(self):
        with self.assertRaises(SystemExit):
            self.send("--device", simulator.DEFAULT_DEVICE)
        self.assertEqual(
            self.send("--device", simulator.DEFAULT_DEVICE, "--force-real-device"),
            simulator.DEFAULT_DEVICE,
        )

    def test_simulator_boot_does_not_lock_out_the_real_esp32(self):
        service = AttendanceService(Path(self.dir.name) / "a.sqlite3", {1: "trung"})
        decide = lambda person_id: {"status": "face_not_ready", "record": False}

        def scan(device, boot, sequence):
            service.process_fingerprint_event(
                DeviceRequest(device, 1, sequence, boot),
                {"event_id": f"{boot}-{sequence}", "fingerprint_id": 1},
                decide,
            )

        scan(simulator.DEFAULT_DEVICE, "real", 1)
        scan(simulator.SIMULATOR_DEVICE, "sim", 1)
        scan(simulator.DEFAULT_DEVICE, "real", 2)  # still accepted

        scan(simulator.DEFAULT_DEVICE, "sim-as-real", 1)
        with self.assertRaises(ReplayError):  # why --force-real-device exists
            scan(simulator.DEFAULT_DEVICE, "real", 3)


if __name__ == "__main__":
    unittest.main()
