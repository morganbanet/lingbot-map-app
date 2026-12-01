"""Summarise the worker's per-frame log of a scan (the newest one by default).

    python scan-log.py [path/to/scan-....jsonl]

Shows what happened minute by minute: how many frames arrived, how long the
model took, gaps in the camera feed, and how far the camera moved. Useful for
telling apart "the model was slow", "the phone stopped sending" and "tracking
was lost".
"""

import json
import statistics
import sys
from pathlib import Path

LOG_DIR = Path.home() / "phone-mapper" / "logs"


def main():
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        logs = sorted(LOG_DIR.glob("scan-*.jsonl"))
        if not logs:
            raise SystemExit(f"no scan logs in {LOG_DIR}")
        path = logs[-1]
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    frames = [row for row in rows if "id" in row]
    print(path)
    if not frames:
        raise SystemExit("the scan received no frames")

    tracked = [row for row in frames if row["state"] == "tracking"]
    states = {}
    for row in frames:
        states[row["state"]] = states.get(row["state"], 0) + 1
    duration = frames[-1]["wall"] - frames[0]["wall"]
    print(f"{len(frames)} frames over {duration:.0f} s: {states}")
    if tracked:
        times = [row["ms"] for row in tracked]
        print(f"model time per frame: median {statistics.median(times):.0f} ms, "
              f"slowest {max(times):.0f} ms, over 1.5 s: {sum(t > 1500 for t in times)}")
        print(f"keyframes: {frames[-1]['keyframes']}")
    gaps = [(row["gap"], row["id"]) for row in frames if row.get("gap") and row["gap"] > 1.0]
    if gaps:
        print(f"gaps over 1 s in the camera feed: {len(gaps)}, longest {max(gaps)[0]:.1f} s")

    print("\n minute  frames  tracked  median ms  max gap s  moved  confidence")
    start = frames[0]["wall"]
    minute, bucket = 0, []

    def flush():
        if not bucket:
            return
        ok = [row for row in bucket if row["state"] == "tracking"]
        moved = 0.0
        positions = [row["position"] for row in ok if "position" in row]
        for a, b in zip(positions, positions[1:]):
            moved += sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5
        median = statistics.median(row["ms"] for row in ok) if ok else 0
        gap = max((row.get("gap") or 0) for row in bucket)
        quality = statistics.mean(row["quality"] for row in ok if "quality" in row) if ok else 0
        print(f" {minute:6d}  {len(bucket):6d}  {len(ok):7d}  {median:9.0f}  {gap:9.1f}  "
              f"{moved:5.2f}  {quality:10.2f}")

    for row in frames:
        while row["wall"] - start >= (minute + 1) * 60:
            flush()
            minute, bucket = minute + 1, []
        bucket.append(row)
    flush()


if __name__ == "__main__":
    main()
