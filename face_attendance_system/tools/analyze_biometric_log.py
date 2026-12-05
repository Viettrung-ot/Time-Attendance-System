"""Summarize a biometric JSONL log written by the app.

Usage:
  ./.venv/bin/python tools/analyze_biometric_log.py            # latest log
  ./.venv/bin/python tools/analyze_biometric_log.py logs/biometric_x.jsonl
  ./.venv/bin/python tools/analyze_biometric_log.py --csv out/   # + CSV tables

Latency statistics include the median and P95/P99 (Plan 8.4.3).
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import BIOMETRIC_LOG_DIR


def load_events(path):
    events = []
    with Path(path).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"warning: bad JSON at line {line_number}", file=sys.stderr)
    return events


def latest_log(log_dir):
    logs = sorted(Path(log_dir).glob("biometric_*.jsonl"))
    if not logs:
        raise SystemExit(f"No biometric log found in {log_dir}")
    return logs[-1]


def percentile(values, q):
    """Nearest-rank percentile (q in 0..100) of a non-empty list."""
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q / 100 * (len(ordered) - 1))))
    return ordered[index]


def describe(values):
    """n, min, mean, median, p95, p99, max of the non-None values."""
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "min": min(values),
        "mean": mean(values),
        "median": median(values),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values),
    }


def stats(values, digits=3):
    d = describe(values)
    if not d["n"]:
        return "n=0"
    return (
        f"n={d['n']} min={d['min']:.{digits}f} mean={d['mean']:.{digits}f} "
        f"median={d['median']:.{digits}f} p95={d['p95']:.{digits}f} "
        f"p99={d['p99']:.{digits}f} max={d['max']:.{digits}f}"
    )


def liveness_resets(events):
    """Liveness session resets with reason, IoU and how long PASSED had lasted."""
    resets = []
    for event in events:
        if event["event"] != "identity_reset":
            continue
        reason = event.get("liveness_reason") or event.get("reason")
        resets.append({
            "t": event["t"],
            "reason": reason,
            "iou": event.get("iou"),
            "passed_for_s": event.get("passed_for_s"),
            "session_person": event.get("session_person"),
        })
    return resets


def liveness_attempts(events):
    """Split liveness events into challenge attempts.

    An attempt starts at the first CHALLENGE status and ends at PASSED
    (success) or at a WAITING / NO_FACE / MULTIPLE_FACES status (failure).
    """
    attempts = []
    current = None

    for event in events:
        if event["event"] != "liveness":
            continue
        status = event["status"]

        if status == "CHALLENGE":
            if current is None:
                current = {
                    "start": event["t"],
                    "target": event.get("blink_target"),
                    "eye_changes": 0,
                }
            current["eye_changes"] += 1
        elif current is not None:
            current["end"] = event["t"]
            current["result"] = "PASSED" if status == "PASSED" else f"FAILED->{status}"
            attempts.append(current)
            current = None

    if current is not None:
        current["result"] = "UNFINISHED"
        attempts.append(current)

    return attempts


def passed_windows(events):
    """Time windows during which liveness status was PASSED."""
    windows = []
    start = None

    for event in events:
        if event["event"] != "liveness":
            continue
        if event["status"] == "PASSED" and start is None:
            start = event["t"]
        elif event["status"] != "PASSED" and start is not None:
            windows.append((start, event["t"], event["status"]))
            start = None

    if start is not None:
        last_t = events[-1]["t"] if events else start
        windows.append((start, last_t, "END_OF_LOG"))

    return windows


def summarize(events, path):
    if not events:
        print(f"{path}: empty log")
        return

    t0 = events[0]["t"]
    rel = lambda t: t - t0
    by_type = Counter(event["event"] for event in events)

    print(f"Log: {path}")
    print(f"Duration: {events[-1]['t'] - t0:.1f}s  events: {dict(by_type)}")

    start = next((e for e in events if e["event"] == "start"), None)
    if start:
        config = {k: v for k, v in start.items() if k not in {"t", "event"}}
        print(f"Config: {json.dumps(config, ensure_ascii=False)}")

    perf = [e for e in events if e["event"] == "perf"]
    if perf:
        print("\n== Performance ==")
        print(f"  fps           {stats([e.get('fps') for e in perf], 2)}")
        for key in ("detector_ms", "liveness_ms", "recognition_ms"):
            print(f"  {key:<13} {stats([e.get(key) for e in perf], 1)}")

    faces = [e for e in events if e["event"] == "faces"]
    if faces:
        counts = Counter(e["count"] for e in faces)
        print("\n== Faces ==")
        print(f"  face-count changes: {dict(sorted(counts.items()))}")

    attempts = liveness_attempts(events)
    print("\n== Liveness attempts ==")
    if not attempts:
        print("  none")
    for index, attempt in enumerate(attempts, 1):
        end = attempt.get("end")
        duration = f"{end - attempt['start']:.1f}s" if end else "-"
        print(
            f"  #{index} at {rel(attempt['start']):7.1f}s  target={attempt['target']}  "
            f"{attempt['result']:<22} duration={duration}  eye_changes={attempt['eye_changes']}"
        )
    passed = [a for a in attempts if a["result"] == "PASSED"]
    if attempts:
        print(
            f"  passed {len(passed)}/{len(attempts)}  "
            f"time-to-pass {stats([a['end'] - a['start'] for a in passed], 1)}"
        )

    eye_events = [e for e in events if e["event"] == "eyes"]
    if eye_events:
        print("\n== Eye trace (per frame while WAITING/CHALLENGE) ==")
        for status, items in sorted(_group(eye_events, "status").items()):
            hist = Counter(min(e["n"], 3) for e in items)
            print(
                f"  {status:<9} frames={len(items)} eyes 0/1/2/3+ = "
                f"{hist[0]}/{hist[1]}/{hist[2]}/{hist[3]}"
            )
        buckets = {}
        for e in eye_events:
            buckets.setdefault(e["face_w"] // 40 * 40, []).append(e.get("ms"))
        for low, values in sorted(buckets.items()):
            print(f"  face {low:3d}-{low + 39}px liveness ms {stats(values, 1)}")

    recognitions = [e for e in events if e["event"] == "recognition"]
    windows = passed_windows(events)
    print("\n== Recognition during PASSED windows ==")
    if not windows:
        print("  no PASSED window")
    for index, (w_start, w_end, ended_by) in enumerate(windows, 1):
        inside = [e for e in recognitions if w_start <= e["t"] <= w_end]
        first_stable = next((e["t"] for e in inside if e["stable_matched"]), None)
        latency = f"{first_stable - w_start:.2f}s" if first_stable else "never"
        persons = Counter(e["stable_person"] for e in inside)
        print(
            f"  #{index} at {rel(w_start):7.1f}s  length={w_end - w_start:.1f}s  "
            f"ended_by={ended_by}  recognitions={len(inside)}"
        )
        print(
            f"      similarity {stats([e['similarity'] for e in inside])}  "
            f"raw_matched={sum(e['raw_matched'] for e in inside)}  "
            f"stable_matched={sum(e['stable_matched'] for e in inside)}"
        )
        print(f"      first stable match after {latency}  stable persons={dict(persons)}")

    if recognitions:
        print("\n== Recognition overall ==")
        for person, items in sorted(
            _group(recognitions, "raw_person").items()
        ):
            print(f"  raw={person:<10} similarity {stats([e['similarity'] for e in items])}")
        for status, items in sorted(
            _group(recognitions, "liveness").items(), key=lambda item: str(item[0])
        ):
            print(
                f"  liveness={str(status):<10} n={len(items)} "
                f"similarity {stats([e['similarity'] for e in items])}"
            )
        unstable = sum(
            1 for e in recognitions if e["raw_matched"] and not e["stable_matched"]
        )
        print(f"  raw matched but stable unknown: {unstable}/{len(recognitions)}")
        print(f"  recognition ms {stats([e.get('ms') for e in recognitions], 1)}")

    resets = Counter(e.get("reason") for e in events if e["event"] == "identity_reset")
    if resets:
        print("\n== Identity resets ==")
        for reason, count in resets.most_common():
            print(f"  {reason}: {count}")

    detailed = liveness_resets(events)
    if any(r["reason"] for r in detailed):
        print("\n== Session resets by cause (Plan 8.4.5) ==")
        for reason, count in Counter(r["reason"] for r in detailed).most_common():
            print(f"  {reason}: {count}")
        ious = [r["iou"] for r in detailed if r["reason"] == "iou_jump"]
        if ious:
            print(f"  iou_jump IoU {stats(ious, 3)}")
        passed_lost = [r for r in detailed if r["passed_for_s"] is not None]
        for r in passed_lost:
            iou = f" iou={r['iou']}" if r["iou"] is not None else ""
            print(f"  PASSED lost at {rel(r['t']):7.1f}s after {r['passed_for_s']} s: "
                  f"{r['reason']}{iou}")

    api_logs = [e for e in events if e["event"] == "api_log"]
    if api_logs:
        durations = [e.get("duration_ms") for e in api_logs]
        if any(d is not None for d in durations):
            print("\n== /api/log server time (ms) ==")
            print(f"  all          {stats(durations, 1)}")
            for status, items in sorted(_group(api_logs, "status").items(), key=lambda i: str(i[0])):
                print(f"  {str(status):<28} {stats([e.get('duration_ms') for e in items], 1)}")
        print("\n== /api/log decisions ==")
        for event in api_logs:
            liveness = (event.get("liveness") or {}).get("status")
            duration = event.get("duration_ms")
            print(
                f"  {rel(event['t']):7.1f}s  http={event['http_status']}  "
                f"ms={'-' if duration is None else f'{duration:.1f}'}  "
                f"status={event.get('status') or event.get('error')}  "
                f"finger={event.get('fingerprint_person_id')}  "
                f"face={event.get('face_person_id')}  liveness={liveness}"
            )

    errors = [e for e in events if e["event"] == "error"]
    if errors:
        print("\n== Errors ==")
        for message, count in Counter(e.get("message") for e in errors).most_common():
            print(f"  {count}x {message}")


def _group(events, key):
    groups = {}
    for event in events:
        groups.setdefault(event.get(key), []).append(event)
    return groups


def write_csv_tables(events, out_dir):
    """perf / api_log / liveness attempts / resets as CSV for eval reports."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = events[0]["t"] if events else 0.0
    tables = {
        "perf.csv": (
            ["t", "rel_s", "fps", "detector_ms", "liveness_ms", "recognition_ms"],
            [{"t": e["t"], "rel_s": round(e["t"] - t0, 3), **{
                k: e.get(k) for k in ("fps", "detector_ms", "liveness_ms", "recognition_ms")}}
             for e in events if e["event"] == "perf"],
        ),
        "api_log.csv": (
            ["t", "rel_s", "http_status", "status", "duration_ms", "fingerprint_person_id",
             "face_person_id", "face_similarity", "liveness_status"],
            [{"t": e["t"], "rel_s": round(e["t"] - t0, 3), "http_status": e.get("http_status"),
              "status": e.get("status") or e.get("error"), "duration_ms": e.get("duration_ms"),
              "fingerprint_person_id": e.get("fingerprint_person_id"),
              "face_person_id": e.get("face_person_id"),
              "face_similarity": e.get("face_similarity"),
              "liveness_status": (e.get("liveness") or {}).get("status")}
             for e in events if e["event"] == "api_log"],
        ),
        "liveness_attempts.csv": (
            ["start", "rel_s", "result", "duration_s", "target"],
            [{"start": a["start"], "rel_s": round(a["start"] - t0, 3), "result": a["result"],
              "duration_s": round(a["end"] - a["start"], 3) if a.get("end") else None,
              "target": a.get("target")}
             for a in liveness_attempts(events)],
        ),
        "session_resets.csv": (
            ["t", "rel_s", "reason", "iou", "passed_for_s", "session_person"],
            [{**r, "rel_s": round(r["t"] - t0, 3)} for r in liveness_resets(events)],
        ),
    }
    for name, (fields, rows) in tables.items():
        with (out_dir / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return sorted(tables)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", help="Log file (default: latest)")
    parser.add_argument("--csv", metavar="DIR", help="also write CSV tables to DIR")
    args = parser.parse_args()
    path = Path(args.path) if args.path else latest_log(BIOMETRIC_LOG_DIR)
    events = load_events(path)
    summarize(events, path)
    if args.csv:
        names = write_csv_tables(events, args.csv)
        print(f"\nCSV written to {args.csv}: {', '.join(names)}")


if __name__ == "__main__":
    main()
