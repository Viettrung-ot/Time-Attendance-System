#!/usr/bin/env python3
"""Sample CPU / RAM / temperature of the attendance service to CSV (Plan 8.4.4).

Runs next to the service (no sudo). One row per interval; prints a summary
at the end (Ctrl+C, --duration, or SIGTERM).

Examples:
  ./.venv/bin/python tools/resource_monitor.py --label idle --duration 300
  ./.venv/bin/python tools/resource_monitor.py --label soak --duration 28800   # 8 h
  ./.venv/bin/python tools/resource_monitor.py --summarize logs/resources_x.csv

Throttling flags (vcgencmd get_throttled) need root; instead the CSV holds
the under-voltage alarm from hwmon (rpi_volt), CPU temperature and clock.
The Pi 4 firmware starts throttling at 80 °C.
"""

import argparse
import csv
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean

import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVICE = "face-attendance"
THERMAL = Path("/sys/class/thermal/thermal_zone0/temp")
CPU_FREQ = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")

FIELDS = [
    "t", "time", "label", "pid", "proc_cpu_pct", "proc_rss_mb", "proc_threads",
    "sys_cpu_pct", "core_cpu_pct", "load1", "mem_available_mb", "mem_used_pct",
    "swap_used_mb", "cpu_temp_c", "cpu_freq_mhz", "undervoltage", "disk_free_gb",
]


def read_number(path, scale=1.0):
    try:
        return round(int(Path(path).read_text().strip()) / scale, 1)
    except (OSError, ValueError):
        return None


def undervoltage_alarm_path():
    for hwmon in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            if (hwmon / "name").read_text().strip() == "rpi_volt":
                return hwmon / "in0_lcrit_alarm"
        except OSError:
            continue
    return None


def service_pid():
    """MainPID of the systemd service, else the first `python ... app.py`."""
    try:
        out = subprocess.run(
            ["systemctl", "show", "-p", "MainPID", "--value", SERVICE],
            capture_output=True, text=True, timeout=3,
        ).stdout.strip()
        if out and out != "0":
            return int(out)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    for proc in psutil.process_iter(["pid", "cmdline"]):
        cmdline = proc.info.get("cmdline") or []
        if any(part.endswith("python") or "python3" in part for part in cmdline[:1]) \
                and "app.py" in cmdline:
            return proc.info["pid"]
    return None


class Sampler:
    def __init__(self, label, pid=None):
        self.label = label
        self.fixed_pid = pid
        self.process = None
        self.uv_path = undervoltage_alarm_path()
        self._just_primed = False
        psutil.cpu_percent(percpu=True)  # prime the system counters
        self._process()
        self._just_primed = False  # primed one interval before the first sample

    def _process(self):
        if self.process is not None and self.process.is_running():
            return self.process
        pid = self.fixed_pid or service_pid()
        self.process = None
        if pid:
            try:
                self.process = psutil.Process(pid)
                # The first cpu_percent() call only starts the counter; the
                # value read right after it is meaningless.
                self.process.cpu_percent()
                self._just_primed = True
            except psutil.Error:
                self.process = None
        return self.process

    def sample(self):
        process = self._process()
        proc = {"pid": None, "proc_cpu_pct": None, "proc_rss_mb": None, "proc_threads": None}
        if process is not None:
            try:
                with process.oneshot():
                    cpu = process.cpu_percent()
                    proc = {
                        "pid": process.pid,
                        "proc_cpu_pct": None if self._just_primed else round(cpu, 1),
                        "proc_rss_mb": round(process.memory_info().rss / 2**20, 1),
                        "proc_threads": process.num_threads(),
                    }
            except psutil.Error:
                self.process = None
            self._just_primed = False

        cores = psutil.cpu_percent(percpu=True)
        memory = psutil.virtual_memory()
        now = time.time()
        return {
            "t": round(now, 3),
            "time": datetime.fromtimestamp(now).isoformat(timespec="seconds"),
            "label": self.label,
            **proc,
            "sys_cpu_pct": round(mean(cores), 1) if cores else None,
            "core_cpu_pct": " ".join(f"{c:.0f}" for c in cores),
            "load1": round(os.getloadavg()[0], 2),
            "mem_available_mb": round(memory.available / 2**20),
            "mem_used_pct": memory.percent,
            "swap_used_mb": round(psutil.swap_memory().used / 2**20),
            "cpu_temp_c": read_number(THERMAL, 1000.0),
            "cpu_freq_mhz": read_number(CPU_FREQ, 1000.0),
            "undervoltage": read_number(self.uv_path) if self.uv_path else None,
            "disk_free_gb": round(psutil.disk_usage("/").free / 2**30, 2),
        }


def _floats(rows, key):
    values = []
    for row in rows:
        try:
            values.append(float(row[key]))
        except (KeyError, TypeError, ValueError):
            continue
    return values


def slope_per_hour(times, values):
    """Least-squares slope (units per hour); None with fewer than 2 points."""
    if len(times) < 2 or len(times) != len(values):
        return None
    t_mean, v_mean = mean(times), mean(values)
    denominator = sum((t - t_mean) ** 2 for t in times)
    if denominator == 0:
        return None
    slope = sum((t - t_mean) * (v - v_mean) for t, v in zip(times, values)) / denominator
    return slope * 3600.0


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q / 100 * (len(ordered) - 1))))
    return ordered[index]


def summarize_rows(rows):
    """Summary dict for a list of CSV rows (strings or numbers)."""
    if not rows:
        return {"samples": 0}
    times = _floats(rows, "t")
    rss_rows = [row for row in rows if row.get("proc_rss_mb") not in (None, "")]
    rss = _floats(rss_rows, "proc_rss_mb")
    proc_cpu = _floats(rows, "proc_cpu_pct")
    sys_cpu = _floats(rows, "sys_cpu_pct")
    temps = _floats(rows, "cpu_temp_c")
    freqs = _floats(rows, "cpu_freq_mhz")
    pids = {row.get("pid") for row in rows if row.get("pid") not in (None, "")}
    undervoltage = any(str(row.get("undervoltage")) in ("1", "1.0") for row in rows)

    def stat(values):
        if not values:
            return None
        return {"mean": round(mean(values), 1), "p95": percentile(values, 95), "max": max(values)}

    return {
        "samples": len(rows),
        "duration_s": round(times[-1] - times[0], 1) if len(times) > 1 else 0.0,
        "proc_cpu_pct": stat(proc_cpu),
        "sys_cpu_pct": stat(sys_cpu),
        "rss_mb": {
            "start": rss[0] if rss else None,
            "end": rss[-1] if rss else None,
            "max": max(rss) if rss else None,
            "slope_mb_per_h": (
                round(slope_per_hour(_floats(rss_rows, "t"), rss), 2)
                if len(rss) > 1 and slope_per_hour(_floats(rss_rows, "t"), rss) is not None
                else None
            ),
        },
        "cpu_temp_c": stat(temps),
        "cpu_freq_mhz_min": min(freqs) if freqs else None,
        "undervoltage_seen": undervoltage,
        "process_restarts": max(0, len(pids) - 1),
    }


def print_summary(summary, path=None):
    if path:
        print(f"\nCSV: {path}")
    if not summary.get("samples"):
        print("no samples")
        return
    rss = summary["rss_mb"]
    print(f"samples={summary['samples']} duration={summary['duration_s']} s "
          f"process restarts={summary['process_restarts']}")
    for key in ("proc_cpu_pct", "sys_cpu_pct", "cpu_temp_c"):
        print(f"  {key:<14} {summary[key]}")
    print(f"  rss_mb         start={rss['start']} end={rss['end']} max={rss['max']} "
          f"slope={rss['slope_mb_per_h']} MB/h")
    print(f"  cpu_freq_mhz   min={summary['cpu_freq_mhz_min']}  "
          f"undervoltage_seen={summary['undervoltage_seen']}")
    temp = summary.get("cpu_temp_c") or {}
    if temp.get("max") is not None and temp["max"] >= 80:
        print("  WARNING: CPU reached 80 °C (firmware throttling threshold)")
    if summary["undervoltage_seen"]:
        print("  WARNING: under-voltage detected (power supply / cable too weak)")


def load_csv(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--label", default="run", help="scenario name stored in each row")
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between samples")
    parser.add_argument("--duration", type=float, default=0, help="seconds (0 = until Ctrl+C)")
    parser.add_argument("--pid", type=int, help="process to watch (default: the service)")
    parser.add_argument("--out", help="CSV path (default: logs/resources_<time>_<label>.csv)")
    parser.add_argument("--summarize", metavar="CSV", help="only summarize an existing CSV")
    args = parser.parse_args(argv)

    if args.summarize:
        print_summary(summarize_rows(load_csv(args.summarize)), args.summarize)
        return 0
    if args.interval <= 0:
        parser.error("--interval must be > 0")

    label = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in args.label)[:40]
    out = Path(args.out) if args.out else (
        PROJECT_ROOT / "logs" / f"resources_{time.strftime('%Y%m%d_%H%M%S')}_{label}.csv"
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    sampler = Sampler(label, args.pid)
    rows = []
    deadline = time.monotonic() + args.duration if args.duration > 0 else None
    print(f"Sampling every {args.interval:g} s -> {out}  (Ctrl+C to stop)")
    with out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        next_tick = time.monotonic()
        try:
            while not stop["flag"] and (deadline is None or time.monotonic() < deadline):
                next_tick += args.interval
                time.sleep(max(0.0, next_tick - time.monotonic()))
                row = sampler.sample()
                writer.writerow(row)
                file.flush()
                rows.append(row)
        except KeyboardInterrupt:
            pass

    print_summary(summarize_rows(rows), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
