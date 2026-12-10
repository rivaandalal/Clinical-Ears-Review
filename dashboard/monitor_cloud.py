"""Bounded Firebase Realtime Database REST access, without embedded credentials."""
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from dashboard.monitor_records import normalize_event


class FirebaseError(RuntimeError):
    pass


# Realtime Database removes nulls and empty containers. These transport hints
# restore only empty values in the known analysis schema, never arbitrary fields.
_TRANSPORT = "_ce_transport"
_ARRAY_LIMITS = {"events": 1200, "episodes": 400, "windows": 1200,
                 "help_calls": 100, "background_events": 1200,
                 "capabilities": 24, "warnings": 12, "detections": 12, "specialist_results": 3, "observation_coverage": 2, "timeline": 10}
_EMPTY_MAPS = {"scores", "summary", "pretrained_context_scores", "help_detection", "temporal", "model_checksums", "class_cutoffs", "background_cutoffs"}


def _empty_kind(path):
    parts = path.split("/")
    if len(parts) == 1:
        if path in _ARRAY_LIMITS:
            return "array"
        if path in _EMPTY_MAPS:
            return "object"
        if path in {"label", "score"}:
            return "null"
        return None
    if parts[0] not in _ARRAY_LIMITS or not re.fullmatch(r"0|[1-9][0-9]{0,3}", parts[1]):
        return None
    if int(parts[1]) >= _ARRAY_LIMITS[parts[0]]:
        return None
    if len(parts) == 2 and parts[0] == "capabilities":
        return "object"
    if (len(parts) == 3 and parts[0] not in {"capabilities", "warnings"}
            and parts[2] in {"scores", "pretrained_context_scores", "background_scores", "accepted_labels", "background_accepted"}):
        return "array" if parts[2] in {"accepted_labels", "background_accepted"} else "object"
    return None


def _encode_event(event):
    clean = normalize_event(event)
    empty = []

    def visit(value, path):
        kind = "null" if value is None else "array" if value == [] else "object" if value == {} else None
        if kind and _empty_kind(path) == kind:
            empty.append({"path": path, "kind": kind})
        if isinstance(value, dict):
            for key, item in value.items():
                visit(item, f"{path}/{key}" if path else key)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, f"{path}/{index}")

    visit(clean, "")
    return dict(clean, **{_TRANSPORT: {"version": 1, "empty": empty}}), clean


def _decode_event(value, key):
    if not isinstance(value, dict):
        raise FirebaseError("Firebase event must be an object")
    # Copy the response so reconstruction cannot mutate cached/test responses.
    restored = json.loads(json.dumps(value))
    restored.pop('Readable_summary', None)  # Derived prose is separate from the exact event contract.
    hints = restored.pop(_TRANSPORT, None)
    if isinstance(hints, dict) and hints.get("version") == 1:
        entries = hints.get("empty", [])
        if isinstance(entries, list) and len(entries) <= 10000:
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                path, kind = entry.get("path"), entry.get("kind")
                if (not isinstance(kind, str) or kind not in {"array", "object", "null"} or not isinstance(path, str)
                        or len(path) > 100 or _empty_kind(path) != kind):
                    continue
                parts = path.split("/")
                if len(parts) > 1:
                    field, index = parts[0], int(parts[1])
                    rows = restored.get(field, [])
                    # If empty array elements were removed, RTDB can return an
                    # integer-keyed object instead of its original JSON array.
                    if isinstance(rows, dict):
                        if any(not re.fullmatch(r"0|[1-9][0-9]{0,3}", item)
                               or int(item) >= _ARRAY_LIMITS[field] for item in rows):
                            continue
                        converted = [None] * (max((int(item) for item in rows), default=-1) + 1)
                        for item, row in rows.items():
                            converted[int(item)] = row
                        rows = converted
                    if not isinstance(rows, list) or len(rows) > _ARRAY_LIMITS[field]:
                        continue
                    while len(rows) <= index:
                        rows.append(None)
                    restored[field] = rows
                    if len(parts) == 2:
                        if rows[index] is None:
                            rows[index] = {}
                        continue
                    if rows[index] is None:
                        rows[index] = {}
                    if not isinstance(rows[index], dict):
                        continue
                    target, name = rows[index], parts[2]
                else:
                    target, name = restored, path
                # Never overwrite data with a transport hint.
                if name not in target or target[name] is None:
                    target[name] = [] if kind == "array" else {} if kind == "object" else None
    event_id = restored.get("event_id")
    if not isinstance(event_id, str) or not event_id:
        restored["event_id"] = str(key)
    return restored


def _event_key(event):
    # UTC chronological keys keep the bounded $key query meaningful while a
    # stable identity suffix makes retries and server restarts idempotent.
    instant = datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00")).astimezone(timezone.utc)
    stamp = f"{instant.year:04d}{instant.month:02d}{instant.day:02d}T{instant.hour:02d}{instant.minute:02d}{instant.second:02d}{instant.microsecond:06d}Z"
    identity = hashlib.sha256(event["event_id"].encode()).hexdigest()
    return f"ce2_{stamp}_{identity}"


@dataclass(frozen=True)
class FirebaseConfig:
    mode: str = "disabled"
    database_url: str = ""
    namespace: str = ""
    path: str = "clinical_ears_v2/events"
    writes: bool = False

    def __post_init__(self):
        if self.mode not in {"disabled", "emulator", "production"}:
            raise ValueError("Firebase mode must be disabled, emulator, or production")
        if not re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", self.path):
            raise ValueError("Firebase path must contain plain path components")
        if self.writes and not self.path.startswith("clinical_ears_v2/"):
            raise ValueError("Writes are restricted to the clinical_ears_v2 namespace")
        if self.mode == "disabled":
            return
        parsed = urlsplit(self.database_url)
        if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
            raise ValueError("Firebase URL must be a database origin without credentials or a path")
        if self.mode == "emulator":
            if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1"}:
                raise ValueError("Emulator must use HTTP on localhost or 127.0.0.1")
            if not re.fullmatch(r"demo-[A-Za-z0-9_-]+", self.namespace):
                raise ValueError("Emulator namespace must start with demo-")
        elif (parsed.scheme != "https" or parsed.port not in {None, 443}
              or not parsed.hostname or not parsed.hostname.endswith((".firebaseio.com", ".firebasedatabase.app"))):
            raise ValueError("Production requires an HTTPS Firebase Realtime Database origin")

    @classmethod
    def from_environment(cls, writes=False):
        return cls(mode=os.environ.get("CE_FIREBASE_MODE", "disabled"),
                   database_url=os.environ.get("CE_FIREBASE_DATABASE_URL", "").rstrip("/"),
                   namespace=os.environ.get("CE_FIREBASE_NAMESPACE", "demo-clinical-ears"),
                   path=os.environ.get("CE_FIREBASE_PATH", "clinical_ears_v2/events"),
                   writes=writes)


class FirebaseClient:
    def __init__(self, config, session=None):
        self.config = config
        self.session = session

    def _request(self, method, params=None, payload=None, key=None, headers=None):
        config = self.config
        if config.mode == "disabled":
            raise FirebaseError("Firebase is not configured; local testing is available")
        query = dict(params or {})
        if config.mode == "emulator":
            query["ns"] = config.namespace
        if key is not None and (not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", key)):
            raise ValueError("Firebase event key is invalid")
        suffix = "/" + key if key is not None else ""
        url = config.database_url.rstrip("/") + "/" + config.path + suffix + ".json"
        if query:
            url += "?" + urlencode(query)
        try:
            if config.mode == "production":
                if self.session is None:
                    import google.auth
                    from google.auth.transport.requests import AuthorizedSession
                    credentials, _ = google.auth.default(scopes=[
                        "https://www.googleapis.com/auth/firebase.database",
                        "https://www.googleapis.com/auth/userinfo.email",
                    ])
                    self.session = AuthorizedSession(credentials)
                response = self.session.request(method, url, json=payload, headers=headers or {}, timeout=10,
                                                allow_redirects=False, stream=True)
                try:
                    if response.status_code == 412:
                        raise FirebaseError("Firebase event changed before saving; retry to verify the existing result")
                    if response.status_code != 200:
                        raise FirebaseError(f"Firebase request failed (HTTP {response.status_code}); check access and configuration")
                    chunks = []
                    length = 0
                    for chunk in response.iter_content(65536):
                        length += len(chunk)
                        if length > 2_000_000:
                            raise FirebaseError("Firebase response exceeds the dashboard limit")
                        chunks.append(chunk)
                    return json.loads(b"".join(chunks))
                finally:
                    response.close()
            data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
            request = Request(url, data=data, method=method,
                              headers={"Content-Type": "application/json", "Authorization": "Bearer owner", **(headers or {})})
            with urlopen(request, timeout=10) as response:
                raw = response.read(2_000_001)
                if len(raw) > 2_000_000:
                    raise FirebaseError("Firebase response exceeds the dashboard limit")
                return json.loads(raw)
        except FirebaseError:
            raise
        except HTTPError as error:
            if error.code == 412:
                raise FirebaseError("Firebase event changed before saving; retry to verify the existing result") from None
            raise FirebaseError(f"Firebase request failed (HTTP {error.code}); check access and configuration") from None
        except (URLError, TimeoutError, OSError):
            raise FirebaseError("Firebase connection failed; check the server and network") from None
        except Exception:
            # Credential-library errors can include file paths or sensitive response data.
            raise FirebaseError("Firebase authentication or response failed; check the setup guide") from None

    def recent(self, limit=200):
        if not isinstance(limit, int) or not 1 <= limit <= 200:
            raise ValueError("Firebase event limit must be 1 through 200")
        result = self._request("GET", {"orderBy": json.dumps("$key"), "limitToLast": limit})
        if result is None:
            return []
        if not isinstance(result, dict):
            raise FirebaseError("Firebase events must be an object keyed by event ID")
        return [_decode_event(value, str(key)) for key, value in result.items() if isinstance(value, dict)]

    def get_event(self, key):
        result = self._request("GET", key=key)
        return None if result is None else _decode_event(result, key)

    def publish(self, event):
        key, _ = self.publish_verified(event)
        return key

    def publish_verified(self, event):
        if not self.config.writes:
            raise FirebaseError("Firebase writes are disabled for this dashboard session")
        if (not isinstance(event, dict) or not isinstance(event.get("event_id"), str)
                or not event["event_id"] or len(event["event_id"]) > 128
                or not isinstance(event.get("timestamp"), str) or not event["timestamp"]):
            raise ValueError("Firebase publication requires an existing event ID and timestamp")
        payload, clean = _encode_event(event)
        key = _event_key(clean)
        from dashboard.device_readable import DEVICE_PATH, SUMMARY_KEY, readable_summary
        summary = readable_summary(clean) if self.config.path == DEVICE_PATH else None
        if summary is not None:
            payload[SUMMARY_KEY] = summary
        existing_raw = self._request("GET", key=key)
        existing = None if existing_raw is None else _decode_event(existing_raw, key)
        if existing is not None:
            try:
                matches = normalize_event(existing) == clean
            except ValueError:
                matches = False
            if not matches:
                raise FirebaseError("Firebase already contains different data for this event; no overwrite was made")
            if summary is not None:
                self.add_readable_summaries({key: existing_raw})
            return key, existing
        # Create only if the key is still absent; a racing writer cannot be overwritten.
        self._request("PUT", payload=payload, key=key, headers={"If-Match": "null_etag"})
        confirmed_raw = self._request("GET", key=key)
        confirmed = None if confirmed_raw is None else _decode_event(confirmed_raw, key)
        try:
            verified = (confirmed is not None and normalize_event(confirmed) == clean
                        and (summary is None or confirmed_raw.get(SUMMARY_KEY) == summary))
        except ValueError:
            verified = False
        if not verified:
            raise FirebaseError("Firebase saved event could not be verified; retry this result to check it safely")
        return key, confirmed


    def add_readable_summaries(self, records, query=None):
        """Add only derived summary children inside the authorized device test path.

        The caller saves its bounded source batch before this operation. A PATCH
        never replaces an event, removes a field, or changes exact numeric data.
        Independent GET verifies both the summaries and all original raw fields.
        """
        from dashboard.device_readable import DEVICE_PATH, SUMMARY_KEY, readable_summary, summary_updates
        if not self.config.writes or self.config.path != DEVICE_PATH:
            raise FirebaseError('Readable backfill is restricted to the writable V2 device test path')
        updates = summary_updates(records)
        if not updates:
            return 0
        self._request('PATCH', payload=updates)
        if query is not None:
            confirmed = self._request('GET', params=query) or {}
        else:
            confirmed = {key: self._request('GET', key=key) for key in records}
        for key, raw in records.items():
            returned = confirmed.get(key)
            original = {k:v for k,v in raw.items() if k != SUMMARY_KEY}
            if (not isinstance(returned, dict)
                    or {k:v for k,v in returned.items() if k != SUMMARY_KEY} != original
                    or returned.get(SUMMARY_KEY) != readable_summary(_decode_event(raw, key))):
                raise FirebaseError('Readable summary read-back mismatch; original data was not replaced')
        return len(updates)
