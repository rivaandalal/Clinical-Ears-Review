#!/usr/bin/env python3
"""Bounded ESP32 WebSocket probe/recording; no model, upload or device writes.

Default is a packet-rate probe. A WAV is written only with --format-confirmed
AND --output, after the user verifies firmware sends signed little-endian
PCM16 mono at --sample-rate. Packet byte rates cannot prove that format.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from urllib.parse import urlsplit, urlunsplit
import wave


def validate_options(url, seconds, sample_rate, output, format_confirmed):
    parsed = urlsplit(url)
    if parsed.scheme not in ("ws", "wss") or not parsed.hostname:
        raise ValueError("--url must be a ws:// or wss:// WebSocket URL.")
    # Accessing .port validates malformed/non-numeric ports before connecting.
    _ = parsed.port
    if not math.isfinite(seconds) or not 0 < seconds <= 120:
        raise ValueError("--seconds must be greater than zero and at most 120.")
    if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or not 1000 <= sample_rate <= 192000:
        raise ValueError("--sample-rate must be an integer between 1000 and 192000 Hz.")
    if format_confirmed:
        if output is None:
            raise ValueError("--format-confirmed requires --output for a WAV recording.")
        path = Path(output)
        if path.suffix.lower() != ".wav":
            raise ValueError("--output must end in .wav.")
        if path.exists() or path.with_suffix(path.suffix + ".json").exists():
            raise FileExistsError("The WAV or its JSON sidecar already exists; choose a new filename.")


def safe_endpoint(url):
    parsed = urlsplit(url)
    # Never save credentials or query tokens in the sidecar.
    hostname = parsed.hostname or ""
    if ":" in hostname:
        hostname = f"[{hostname}]"
    return urlunsplit((parsed.scheme, hostname + (f":{parsed.port}" if parsed.port else ""), parsed.path, "", ""))


async def collect(url, seconds=20, sample_rate=16000, output=None,
                  format_confirmed=False, stall_seconds=5, gap_seconds=0.5):
    """Receive one bounded session; preserve byte fragments across packets.

    Receive gaps are observations of host timing, not proof that samples were
    lost. Without sequence numbers/timestamps, true continuity is unverified.
    The recording concatenates received samples; gaps are NOT filled with zeros.
    """
    validate_options(url, seconds, sample_rate, output, format_confirmed)
    if not math.isfinite(stall_seconds) or not 0 < stall_seconds <= 5:
        raise ValueError("stall_seconds must be greater than zero and at most five.")
    if not math.isfinite(gap_seconds) or not 0 < gap_seconds <= stall_seconds:
        raise ValueError("gap_seconds must be positive and no greater than stall_seconds.")
    import websockets

    created = datetime.now(timezone.utc).isoformat()
    expected_rate = sample_rate * 2
    sample_limit = max(1, int(sample_rate * seconds))
    destination = Path(output) if format_confirmed else None
    sidecar = destination.with_suffix(destination.suffix + ".json") if destination else None
    stats = {"binary_packets": 0, "binary_bytes": 0, "text_packets": 0, "empty_binary_packets": 0,
             "smallest_packet_bytes": None, "largest_packet_bytes": 0, "odd_length_packets": 0}
    gaps = []
    gap_count, max_gap = 0, 0.0
    pending = b""
    sample_count, truncated_bytes = 0, 0
    sink, wav = None, None
    connected_at, first_audio_at, last_audio_at, receive_finished_at = None, None, None, None
    stop_reason, error_type = "duration_limit", None
    container_seen = False
    prefix = b""
    started = time.monotonic()
    try:
        async with websockets.connect(url, max_size=262144, max_queue=4,
                                      open_timeout=min(5, seconds), close_timeout=1) as socket:
            connected_at = time.monotonic()
            deadline = connected_at + seconds
            while True:
                now = time.monotonic()
                last_activity = last_audio_at if last_audio_at is not None else connected_at
                remaining = min(deadline - now, stall_seconds - (now - last_activity))
                if remaining <= 0:
                    stop_reason = "duration_limit" if now >= deadline else "no_binary_audio_timeout"
                    break
                try:
                    message = await asyncio.wait_for(socket.recv(), remaining)
                except asyncio.TimeoutError:
                    now = time.monotonic()
                    stop_reason = "duration_limit" if now >= deadline else "no_binary_audio_timeout"
                    break
                received_at = time.monotonic()
                if not isinstance(message, bytes):
                    stats["text_packets"] += 1
                    continue
                if not message:
                    stats["empty_binary_packets"] += 1
                    continue
                interval = received_at - (last_audio_at if last_audio_at is not None else connected_at)
                max_gap = max(max_gap, interval)
                if interval > gap_seconds:
                    gap_count += 1
                    if len(gaps) < 100:
                        gaps.append({"after_wall_seconds": round(received_at - connected_at - interval, 6),
                                     "gap_wall_seconds": round(interval, 6)})
                if first_audio_at is None:
                    first_audio_at = received_at
                last_audio_at = received_at
                size = len(message)
                stats["binary_packets"] += 1
                stats["binary_bytes"] += size
                stats["smallest_packet_bytes"] = min(stats["smallest_packet_bytes"] or size, size)
                stats["largest_packet_bytes"] = max(stats["largest_packet_bytes"], size)
                stats["odd_length_packets"] += size % 2
                prefix = (prefix + message)[:12]
                if len(prefix) == 12 and prefix[:4] == b"RIFF" and prefix[8:12] == b"WAVE":
                    container_seen = True
                    if format_confirmed:
                        stop_reason = "unexpected_wav_container_raw_pcm_required"
                        break
                if not format_confirmed:
                    continue
                raw = pending + message
                complete = len(raw) - len(raw) % 2
                pending = raw[complete:]
                writable = min(complete, (sample_limit - sample_count) * 2)
                truncated_bytes += complete - writable
                if writable:
                    if wav is None:
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        # Exclusive file creation also handles concurrent recorder races.
                        sink = destination.open("xb")
                        wav = wave.open(sink, "wb")
                        wav.setnchannels(1)
                        wav.setsampwidth(2)
                        wav.setframerate(sample_rate)
                    wav.writeframesraw(raw[:writable])
                    sample_count += writable // 2
                if sample_count >= sample_limit:
                    stop_reason = "audio_sample_limit"
                    break
            receive_finished_at = time.monotonic()
    except asyncio.CancelledError:
        stop_reason = "interrupted"
    except websockets.exceptions.ConnectionClosed:
        stop_reason = "connection_closed"
    except (OSError, websockets.exceptions.WebSocketException, asyncio.TimeoutError) as exc:
        stop_reason = "connection_error"
        error_type = type(exc).__name__
    finally:
        # Header sizes are finalized even on timeout/disconnect.
        if wav is not None:
            wav.close()
        if sink is not None:
            sink.close()
    ended = time.monotonic()
    receive_wall = (receive_finished_at or ended) - connected_at if connected_at is not None else 0.0
    audio_seconds = sample_count / sample_rate
    byte_rate = stats["binary_bytes"] / receive_wall if receive_wall > 0 else None
    reasons = []
    if not stats["binary_bytes"]:
        reasons.append("no_binary_audio")
    if gap_count:
        reasons.append("observed_receive_gaps")
    if pending:
        reasons.append("incomplete_final_sample_byte_discarded")
    if stop_reason in ("connection_closed", "connection_error", "no_binary_audio_timeout", "interrupted"):
        reasons.append(stop_reason)
    if container_seen:
        reasons.append("wav_header_seen_in_expected_raw_stream")
    if truncated_bytes:
        reasons.append("received_packet_trimmed_to_audio_limit")
    report = {"schema_version": 1, "mode": "record" if format_confirmed else "probe",
              "created_at": created, "endpoint": safe_endpoint(url), "stop_reason": stop_reason,
              "connection_error_type": error_type, "requested_seconds": seconds,
              "assumed_format": {"encoding": "signed_pcm", "sample_bits": 16, "byte_order": "little",
                                 "channels": 1, "sample_rate": sample_rate},
              "format_confirmed_by_user": bool(format_confirmed), "format_verified_by_tool": False,
              "expected_bytes_per_second_under_assumption": expected_rate,
              "observed_bytes_per_second": byte_rate,
              "observed_to_expected_byte_rate_ratio": byte_rate / expected_rate if byte_rate is not None else None,
              "actual_audio_samples_written": sample_count, "audio_duration_seconds_under_assumed_rate": audio_seconds,
              "receive_wall_seconds": receive_wall, "total_wall_seconds": ended - started,
              "audio_to_receive_wall_duration_ratio": audio_seconds / receive_wall if receive_wall > 0 and format_confirmed else None,
              "first_binary_wall_seconds": first_audio_at - connected_at if first_audio_at is not None else None,
              "last_binary_wall_seconds": last_audio_at - connected_at if last_audio_at is not None else None,
              "packet_stats": stats, "discarded_final_fragment_bytes": len(pending),
              "bytes_trimmed_at_sample_limit": truncated_bytes,
              "gap_threshold_seconds": gap_seconds, "receive_gap_count": gap_count,
              "max_receive_gap_seconds": max_gap, "receive_gaps": gaps, "gap_details_truncated": gap_count > len(gaps),
              "integrity": {"status": "needs_review" if reasons else "no_observed_issue",
                            "flags": reasons, "continuity_verified": False,
                            "note": "Host timing cannot prove sample continuity or PCM format. Receive gaps are not filled; review before labeling."},
              "output_wav": str(destination.resolve()) if wav is not None else None,
              "output_metadata": str(sidecar.resolve()) if wav is not None else None,
              "probe_note": "Byte rates do not establish true sample rate, bit depth, channel count or endianness."}
    if wav is not None:
        with sidecar.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--output", type=Path, help="New WAV filename; a .wav.json sidecar is also written")
    parser.add_argument("--format-confirmed", action="store_true", help="Confirm firmware sends signed PCM16 little-endian mono at --sample-rate")
    args = parser.parse_args(argv)
    try:
        report = asyncio.run(collect(args.url, args.seconds, args.sample_rate, args.output, args.format_confirmed))
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(1, f"Recorder stopped: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Recorder interrupted. Inspect any partial WAV before use.\n")
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["stop_reason"] == "interrupted":
        return 130
    return 1 if report["stop_reason"] in ("connection_error", "no_binary_audio_timeout", "unexpected_wav_container_raw_pcm_required") else 0


if __name__ == "__main__":
    raise SystemExit(main())
