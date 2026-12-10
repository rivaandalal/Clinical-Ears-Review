#!/usr/bin/env python3
"""Read macOS memory pressure without loading an ML framework or stressing RAM.

The sysctl exports dispatch flags (1/2/4), not the XNU internal enum (0/1/2/3).
Source: apple-oss-distributions/xnu, bsd/kern/kern_memorystatus_notify.c,
sysctl_memorystatus_vm_pressure_level. It is a private API and may be unavailable.
No use is made of memory_pressure's free-memory percentage as a pressure level.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import time
from typing import Any


PRESSURE_NAMES = {1: "normal", 2: "warning", 4: "critical"}
PAGE_FIELDS = {
    "Pages free": "free",
    "Pages active": "active",
    "Pages inactive": "inactive",
    "Pages speculative": "speculative",
    "Pages wired down": "wired",
    "Pages purgeable": "purgeable",
    "File-backed pages": "file_backed",
    "Anonymous pages": "anonymous",
    "Pages occupied by compressor": "compressor_physical",
    "Pages stored in compressor": "compressor_logical",
}


def command_output(args: list[str]) -> tuple[str | None, str | None]:
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"{Path(args[0]).name}: {exc}"
    if result.returncode:
        detail = result.stderr.strip() or f"exit status {result.returncode}"
        return None, f"{Path(args[0]).name}: {detail}"
    return result.stdout.strip(), None


def parse_vm_stat(text: str) -> dict[str, Any]:
    page_match = re.search(r"page size of\s+(\d+)\s+bytes", text)
    if not page_match:
        raise ValueError("vm_stat page size was not found")
    page_size = int(page_match.group(1))
    counters = {
        key.strip().strip('"'): int(value)
        for key, value in re.findall(r'^([^:\n]+):\s+(\d+)\.?\s*$', text, re.MULTILINE)
    }
    memory_bytes = {
        name: counters[source] * page_size
        for source, name in PAGE_FIELDS.items()
        if source in counters
    }
    return {
        "page_size_bytes": page_size,
        "memory_bytes": memory_bytes,
        "counters": counters,
        "note": "Categories overlap; do not sum them. Event counters are cumulative since boot.",
    }


def parse_processes(text: str, limit: int = 8) -> list[dict[str, Any]]:
    result = []
    for line in text.splitlines():
        parts = line.split(None, 2)
        if len(parts) != 3:
            continue
        try:
            pid, rss_kib = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        # comm, unlike args/command, does not include tokens or command arguments.
        result.append({"pid": pid, "rss_bytes": rss_kib * 1024, "name": Path(parts[2]).name})
    return sorted(result, key=lambda item: item["rss_bytes"], reverse=True)[:limit]


# def memory_snapshot() -> dict[str, Any]:
#     result: dict[str, Any] = {
#         "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
#         "platform": platform.system(),
#         "pressure": "unknown",
#         "pressure_raw": None,
#         "physical_memory_bytes": None,
#         "vm_stat": None,
#         "swap_usage": None,
#         "largest_processes": [],
#         "notes": [],
#     }
#     if result["platform"] != "Darwin":
#         result["notes"].append("This read-only monitor supports macOS. Pressure is unknown on this platform.")
#         return result

#     pressure, error = command_output(["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"])
#     if error:
#         result["notes"].append(error)
#     elif pressure is not None:
#         try:
#             result["pressure_raw"] = int(pressure)
#             result["pressure"] = PRESSURE_NAMES.get(int(pressure), "unknown")
#         except ValueError:
#             result["notes"].append("The memory-pressure sysctl returned an unrecognized value.")

#     total, error = command_output(["/usr/sbin/sysctl", "-n", "hw.memsize"])
#     if error:
#         result["notes"].append(error)
#     elif total is not None:
#         try:
#             result["physical_memory_bytes"] = int(total)
#         except ValueError:
#             result["notes"].append("Physical memory size could not be parsed.")

#     vm_text, error = command_output(["/usr/bin/vm_stat"])
#     if error:
#         result["notes"].append(error)
#     elif vm_text is not None:
#         try:
#             result["vm_stat"] = parse_vm_stat(vm_text)
#         except ValueError as exc:
#             result["notes"].append(str(exc))

#     swap, error = command_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"])
#     if error:
#         result["notes"].append(error)
#     else:
#         result["swap_usage"] = swap

#     processes, error = command_output(["/bin/ps", "-axo", "pid=,rss=,comm="])
#     if error:
#         result["notes"].append(error)
#     elif processes is not None:
#         result["largest_processes"] = parse_processes(processes)

#     if result["pressure"] == "unknown":
#         result["notes"].append(
#             "Pressure could not be verified. Check Activity Monitor > Memory; free RAM is not pressure."
#         )
#     return result


def memory_snapshot() -> dict[str, Any]:
    result: dict[str, Any] = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "platform": platform.system(),
        "pressure": "unknown",
        "pressure_raw": None,
        "physical_memory_bytes": None,
        "vm_stat": None,
        "swap_usage": None,
        "largest_processes": [],
        "notes": [],
    }
    if result["platform"] != "Darwin":
        result["notes"].append("This read-only monitor supports macOS. Pressure is unknown on this platform.")
        return result

    pressure, error = command_output(["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"])
    if error:
        result["notes"].append(error)
    elif pressure is not None:
        try:
            result["pressure_raw"] = int(pressure)
            result["pressure"] = PRESSURE_NAMES.get(int(pressure), "unknown")
        except ValueError:
            result["notes"].append("The memory-pressure sysctl returned an unrecognized value.")

    total, error = command_output(["/usr/sbin/sysctl", "-n", "hw.memsize"])
    if error:
        result["notes"].append(error)
    elif total is not None:
        try:
            result["physical_memory_bytes"] = int(total)
        except ValueError:
            result["notes"].append("Physical memory size could not be parsed.")

    vm_text, error = command_output(["/usr/bin/vm_stat"])
    if error:
        result["notes"].append(error)
    elif vm_text is not None:
        try:
            result["vm_stat"] = parse_vm_stat(vm_text)
        except ValueError as exc:
            result["notes"].append(str(exc))

    swap, error = command_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"])
    if error:
        result["notes"].append(error)
    else:
        result["swap_usage"] = swap

    processes, error = command_output(["/bin/ps", "-axo", "pid=,rss=,comm="])
    if error:
        result["notes"].append(error)
    elif processes is not None:
        result["largest_processes"] = parse_processes(processes)

    if result["pressure"] == "unknown":
        result["notes"].append(
            "Pressure could not be verified. Check Activity Monitor > Memory; free RAM is not pressure."
        )
    return result


def format_snapshot(snapshot: dict[str, Any]) -> str:
    pressure = snapshot["pressure"]
    lines = [f"{snapshot['timestamp']} | Memory pressure: {pressure.upper()}"]
    gib = 1024 ** 3
    total = snapshot["physical_memory_bytes"]
    if total is not None:
        lines.append(f"Physical RAM: {total / gib:.1f} GiB")
    if snapshot["vm_stat"]:
        values = snapshot["vm_stat"]["memory_bytes"]
        fields = [f"{name}: {values[name] / gib:.2f} GiB" for name in ("wired", "compressor_physical", "free") if name in values]
        lines.append(" | ".join(fields) + " (context only; free RAM is not a pressure indicator)")
    if snapshot["swap_usage"]:
        lines.append(f"Swap: {snapshot['swap_usage']}")
    if snapshot["largest_processes"]:
        lines.append("Largest processes by RSS (shared pages may be counted in more than one process):")
        for item in snapshot["largest_processes"]:
            lines.append(f"  {item['pid']:>6}  {item['rss_bytes'] / (1024 ** 2):>8.1f} MiB  {item['name']}")
    if pressure in {"warning", "critical"}:
        lines.append("Stop the inference/training job you started, then recheck before continuing.")
    for note in snapshot["notes"]:
        lines.append(f"Note: {note}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit JSON; with --watch, emit one JSON object per line.")
    parser.add_argument("--watch", type=float, metavar="SECONDS", help="Poll at this interval (at least 2 seconds); Ctrl+C stops.")
    parser.add_argument("--samples", type=int, default=0, help="Stop after this many snapshots; 0 means until Ctrl+C when watching.")
    parser.add_argument("--fail-on-pressure", action="store_true", help="Exit 2 on warning/critical; exit 3 when pressure is unknown.")
    args = parser.parse_args()
    if args.watch is not None and (not math.isfinite(args.watch) or args.watch < 2):
        parser.error("--watch must be finite and at least 2 seconds")
    if args.samples < 0:
        parser.error("--samples must be nonnegative")
    count = 0
    try:
        while True:
            snapshot = memory_snapshot()
            print(json.dumps(snapshot) if args.json else format_snapshot(snapshot), flush=True)
            count += 1
            if args.fail_on_pressure:
                if snapshot["pressure"] in {"warning", "critical"}:
                    return 2
                if snapshot["pressure"] == "unknown":
                    return 3
            if args.watch is None or (args.samples and count >= args.samples):
                return 0
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
