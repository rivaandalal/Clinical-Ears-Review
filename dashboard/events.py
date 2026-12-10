"""Small, validated event records; audio, file paths, and patient names stay out."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import threading
import uuid

STATUSES = {"target_detected", "no_target_detected", "uncertain", "stream_unavailable",
            "stream_connected", "monitoring_stopped", "resource_stop"}


def number(value, maximum=1000000):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and 0 <= value <= maximum)


def analysis_details(record):
    """Retain a bounded, explicit analysis schema; never arbitrary model output."""
    clean = {}
    if record.get('quality') in {'valid','partial_invalid'}:
        clean['quality']=record['quality']
    if isinstance(record.get("pretrained_context_scores"), dict):
        clean["pretrained_context_scores"] = {str(k)[:100]: float(v) for k, v in list(record["pretrained_context_scores"].items())[:32] if number(v, 1)}
    for key in ("duration_seconds", "analysis_version"):
        if number(record.get(key)):
            clean[key] = record[key]
    if record.get("audio_state") in {"quiet", "silence", "background", "target_activity", "mixed", "uncertain", "unavailable"}:
        clean["audio_state"] = record["audio_state"]
    for field, limit in (("events", 1200), ("episodes", 400), ("windows", 1200), ("help_calls", 100), ("background_events", 1200)):
        if not isinstance(record.get(field), list):
            continue
        rows = []
        for item in record[field][:limit]:
            if not isinstance(item, dict):
                continue
            row = {}
            for key in ("label", "kind", "status", "reason", "phrase", "method", "support_status", "audio_state"):
                if isinstance(item.get(key), str):
                    row[key] = item[key][:160]
            if isinstance(item.get("source"), str) and re.fullmatch(r"[A-Za-z0-9_. -]{1,100}", item["source"]):
                row["source"] = item["source"]
            for key in ("start_seconds", "end_seconds", "duration_seconds", "active_seconds", "context_start_seconds", "context_end_seconds", "event_count", "window_count"):
                if number(item.get(key)):
                    row[key] = item[key]
            for key in ("score", "peak_score", "mean_score"):
                if number(item.get(key), 1):
                    row[key] = item[key]
            if isinstance(item.get("experimental"), bool):
                row["experimental"] = item["experimental"]
            if isinstance(item.get("scores"), dict):
                row["scores"] = {str(k)[:100]: float(v) for k, v in list(item["scores"].items())[:40] if number(v, 1)}
            if isinstance(item.get("pretrained_context_scores"), dict):
                row["pretrained_context_scores"] = {str(k)[:100]: float(v) for k, v in list(item["pretrained_context_scores"].items())[:32] if number(v, 1)}
            if row:
                rows.append(row)
        clean[field] = rows
    if isinstance(record.get("summary"), dict):
        summary_keys = {"event_count", "repeated_episode_count", "sustained_episode_count", "help_call_count",
                        "quiet_seconds", "background_seconds", "uncertain_seconds", "unavailable_seconds", "target_activity_seconds"}
        clean["summary"] = {k: v for k, v in record["summary"].items() if k in summary_keys and number(v)}
    if isinstance(record.get("capabilities"), list):
        clean["capabilities"] = [{key: str(item[key])[:400] for key in ("label", "status", "method", "limitation") if key in item}
                                  for item in record["capabilities"][:24] if isinstance(item, dict)]
    if isinstance(record.get("warnings"), list):
        clean["warnings"] = [str(item)[:400] for item in record["warnings"][:12]]
    speech = record.get("help_detection", record.get("speech"))
    if isinstance(speech, dict):
        clean["help_detection"] = {key: str(speech[key])[:400]
                                    for key in ("status", "reason", "language", "method", "limitation") if key in speech}
    if isinstance(record.get("temporal"), dict):
        clean["temporal"] = {key: str(record["temporal"][key])[:400] for key in ("status", "count_unit", "limitation") if key in record["temporal"]}
        for key in ("resolution_seconds", "context_seconds", "repeat_gap_seconds", "sustained_seconds"):
            if number(record["temporal"].get(key)):
                clean["temporal"][key] = record["temporal"][key]
    return clean


def normalize_event(record, device_id=None, model_id=None):
    if not isinstance(record, dict):
        raise ValueError("Event must be an object")
    status = record.get("status")
    legacy = status is None and bool(record.get("sound_type"))
    if legacy:
        status = "target_detected"
    if status not in STATUSES:
        raise ValueError("Event has an unsupported state")
    device = device_id if device_id is not None else record.get("device_id", "LOCAL-TEST")
    if not isinstance(device, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", device):
        raise ValueError("Device ID must be 1–64 letters, digits, hyphens, or underscores")
    timestamp = record.get("timestamp") or datetime.now(timezone.utc).isoformat()
    try:
        parsed = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        timestamp = parsed.astimezone(timezone.utc).isoformat()
    except (TypeError, ValueError):
        raise ValueError("Event timestamp must be ISO 8601") from None
    event = {"schema_version": 2, "event_id": str(record.get("event_id") or uuid.uuid4().hex)[:128],
             "timestamp": timestamp, "device_id": device, "status": status,
             "reason": str(record.get("reason", "legacy_event" if legacy else "unspecified"))[:160],
             "label": None, "score": None, "scores": {}, "probability_calibrated": False,
             "model_id": str(model_id or record.get("model_id", "legacy_unverified" if legacy else "unspecified"))[:128]}
    label = record.get("label", record.get("sound_type"))
    if status == "target_detected":
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Detected events need a label")
        event["label"] = label[:100]
    score = record.get("score", record.get("confidence"))
    if score is not None:
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Event score must be a finite number from 0 to 1")
        event["score"] = float(score)
    scores = record.get("scores", {})
    if isinstance(scores, dict):
        for key, value in list(scores.items())[:32]:
            if (isinstance(value, (int, float)) and not isinstance(value, bool)
                    and math.isfinite(value) and 0 <= value <= 1):
                event["scores"][str(key)[:100]] = float(value)
    for key in ("start_seconds", "end_seconds"):
        value = record.get(key)
        if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
            event[key] = float(value)
    event.update(analysis_details(record))
    return event


class EventStore:
    def __init__(self, path, limit=500):
        self.path = Path(path)
        self.limit = limit
        self.lock = threading.RLock()
        self.events = []
        if self.path.exists():
            if self.path.stat().st_size > 4_000_000:
                raise ValueError("Local event store exceeds 4 MB; archive it before restarting")
            loaded = json.loads(self.path.read_text())
            self.events = [normalize_event(record) for record in loaded][-limit:]

    def append(self, event):
        with self.lock:
            proposed = (self.events + [normalize_event(event)])[-self.limit:]
            encoded = json.dumps(proposed, allow_nan=False)
            while len(encoded.encode()) > 4_000_000 and len(proposed) > 1:
                proposed.pop(0)
                encoded = json.dumps(proposed, allow_nan=False)
            if len(encoded.encode()) > 4_000_000:
                raise ValueError("Analysis metadata exceeds the local storage limit")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(encoded)
            temporary.replace(self.path)
            self.events = proposed

    def recent(self):
        with self.lock:
            return list(reversed(self.events))

    def get(self, event_id):
        with self.lock:
            return next((event for event in self.events if event["event_id"] == event_id), None)
