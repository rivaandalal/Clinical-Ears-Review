"""Firebase transport semantics without credentials, inference, or cloud access."""
from copy import deepcopy
import json
import unittest

from dashboard.monitor_records import normalize_event
from dashboard.monitor_cloud import FirebaseClient, FirebaseConfig, FirebaseError, _decode_event


def firebase_store(value):
    """RTDB deletes null and empty containers; arrays are integer-keyed children."""
    if isinstance(value, list):
        value = {str(index): item for index, item in enumerate(value)}
    if isinstance(value, dict):
        result = {key: stored for key, item in value.items()
                  if (stored := firebase_store(item)) is not None}
        return result or None
    return value


def firebase_read(value):
    if isinstance(value, dict):
        result = {key: firebase_read(item) for key, item in value.items()}
        if result and all(key.isdigit() and str(int(key)) == key for key in result):
            last = max(int(key) for key in result)
            if len(result) > (last + 1) / 2:
                rows = [None] * (last + 1)
                for key, item in result.items():
                    rows[int(key)] = item
                return rows
        return result
    return deepcopy(value)


class MemoryFirebase(FirebaseClient):
    def __init__(self, database=None, writes=True):
        super().__init__(FirebaseConfig(mode="emulator", database_url="http://127.0.0.1:9000",
                                        namespace="demo-clinical-ears", writes=writes))
        self.database = database if database is not None else {}
        self.calls = []
        self.fail_after_put = False
        self.alter_readback = False
        self.racing_event = None

    def _request(self, method, params=None, payload=None, key=None, headers=None):
        self.calls.append((method, key, deepcopy(params), deepcopy(headers)))
        if method == "GET":
            if key is None:
                keys = sorted(self.database)[-params["limitToLast"]:]
                return {item: firebase_read(self.database[item]) for item in keys} or None
            result = firebase_read(self.database.get(key))
            if self.alter_readback and any(call[0] == "PUT" for call in self.calls) and result:
                result["duration_seconds"] = 999
            return result
        if method == "PUT":
            if self.racing_event is not None:
                self.database[key] = firebase_store(self.racing_event)
            if (headers or {}).get("If-Match") != "null_etag":
                raise AssertionError("A publish must be create-only")
            if key in self.database:
                raise FirebaseError("Firebase event changed before saving; retry to verify the existing result")
            self.database[key] = firebase_store(payload)
            if self.fail_after_put:
                raise FirebaseError("Connection failed after the write")
            return firebase_read(self.database[key])
        raise AssertionError(f"Unexpected method: {method}")


def event(**updates):
    record = {"status": "no_target_detected", "reason": "silence", "audio_state": "quiet",
              "event_id": "recording-123", "timestamp": "2026-10-11T10:30:00+00:00",
              "duration_seconds": 6, "events": [], "episodes": [], "windows": [],
              "background_events": [], "help_calls": [], "warnings": [], "capabilities": [],
              "summary": {"quiet_seconds": 6, "event_count": 0}, "model_id": "nonverbal-v1"}
    record.update(updates)
    return normalize_event(record)


class FirebaseRoundTripTests(unittest.TestCase):
    def test_quiet_record_restores_nulls_and_empty_analysis_arrays(self):
        client = MemoryFirebase()
        original = event()
        key, confirmed = client.publish_verified(original)
        self.assertEqual(confirmed, original)
        self.assertEqual(client.get_event(key), original)
        self.assertEqual(client.recent(), [original])
        stored = client.database[key]
        self.assertNotIn("label", stored)
        self.assertNotIn("events", stored)
        self.assertIn("_ce_transport", stored)
        self.assertNotIn("_ce_transport", confirmed)
        self.assertEqual(confirmed["event_id"], "recording-123")

    def test_full_analysis_and_scores_survive_cloud_transport(self):
        original = event(status="target_detected", reason="accepted", label="Coughing_Audios", score=.8,
            audio_state="mixed", scores={"Coughing_Audios": .8, "Background": .1},
            events=[{"label": "Coughing_Audios", "start_seconds": 0, "end_seconds": 1,
                     "score": .8, "scores": {}, "pretrained_context_scores": {}}],
            episodes=[{"label": "Coughing_Audios", "kind": "repeated", "event_count": 2,
                       "start_seconds": 0, "end_seconds": 4, "active_seconds": 2}],
            windows=[{"status": "target_detected", "start_seconds": 0, "end_seconds": 1,
                      "label": "Coughing_Audios", "score": .8, "scores": {"Coughing_Audios": .8}},
                     {"status": "no_target_detected", "audio_state": "quiet", "start_seconds": 1,
                      "end_seconds": 3, "scores": {}}],
            summary={"event_count": 2, "quiet_seconds": 4, "target_activity_seconds": 2},
            capabilities=[{"label": "Cough", "status": "experimental"}],
            temporal={"resolution_seconds": 1, "count_unit": "Acoustic regions"},
            help_detection={"status": "unavailable"}, pretrained_context_scores={})
        key, returned = MemoryFirebase().publish_verified(original)
        self.assertEqual(returned, original)
        self.assertTrue(key.startswith("ce2_20261011T103000000000Z_"))

    def test_idempotent_retry_and_restart_make_only_one_write(self):
        client = MemoryFirebase()
        original = event()
        first = client.publish(original)
        self.assertEqual(client.publish(original), first)
        restarted = MemoryFirebase(client.database)
        self.assertEqual(restarted.publish(original), first)
        self.assertEqual(len(client.database), 1)
        self.assertEqual([call[0] for call in client.calls], ["GET", "PUT", "GET", "GET"])
        self.assertEqual([call[0] for call in restarted.calls], ["GET"])

    def test_ambiguous_write_failure_can_be_retried_without_duplicates(self):
        client = MemoryFirebase()
        client.fail_after_put = True
        with self.assertRaises(FirebaseError):
            client.publish(event())
        restarted = MemoryFirebase(client.database)
        key, returned = restarted.publish_verified(event())
        self.assertIn(key, client.database)
        self.assertEqual(returned, event())
        self.assertEqual(len(client.database), 1)
        self.assertEqual([call[0] for call in restarted.calls], ["GET"])

    def test_conflicting_existing_record_is_not_overwritten(self):
        client = MemoryFirebase()
        key = client.publish(event())
        before = deepcopy(client.database[key])
        with self.assertRaisesRegex(FirebaseError, "different data"):
            client.publish(event(duration_seconds=12))
        self.assertEqual(client.database[key], before)
        self.assertEqual(sum(call[0] == "PUT" for call in client.calls), 1)

    def test_racing_writer_is_not_overwritten(self):
        client = MemoryFirebase()
        client.racing_event = event(duration_seconds=12)
        with self.assertRaisesRegex(FirebaseError, "changed before saving"):
            client.publish(event())
        self.assertEqual(next(iter(client.database.values()))["duration_seconds"], 12)

    def test_altered_readback_is_not_reported_as_verified(self):
        client = MemoryFirebase()
        client.alter_readback = True
        with self.assertRaisesRegex(FirebaseError, "could not be verified"):
            client.publish_verified(event())
        self.assertEqual(len(client.database), 1)

    def test_empty_nested_objects_restore_even_if_rtdb_changes_array_shape(self):
        client = MemoryFirebase()
        original = event(capabilities=[{}, {"label": "Cough"}, {}],
                         windows=[{"scores": {}}], summary={}, help_detection={}, temporal={})
        _, returned = client.publish_verified(original)
        self.assertEqual(returned, original)
        self.assertEqual(returned["capabilities"], [{}, {"label": "Cough"}, {}])
        self.assertEqual(returned["windows"], [{"scores": {}}])

    def test_transport_hints_cannot_restore_unknown_or_unbounded_fields(self):
        entries = [{"path": "patient/name", "kind": "object"},
                   {"path": "windows/999999999/scores", "kind": "object"},
                   {"path": "events/0/source", "kind": "array"},
                   {"path": "events/0/source"},
                   {"path": "events", "kind": "object"},
                   {"path": "events", "kind": "array"}]
        result = _decode_event({"_ce_transport": {"version": 1, "empty": entries}}, "legacy-key")
        self.assertEqual(result, {"event_id": "legacy-key", "events": []})

    def test_malformed_transport_hints_do_not_crash_collection_reads(self):
        cases = [
            {"path": "events", "kind": []},
            {"path": "events", "kind": {}},
            {"path": [], "kind": "array"},
            {"path": {}, "kind": "array"},
            {"path": None, "kind": "object"},
            {"path": "windows/-1/scores", "kind": "object"},
            {"path": "windows/0/scores", "kind": "object"},
            {"path": "windows/0/pretrained_context_scores", "kind": "object"},
        ]
        for rows in ("invalid", True, 1, {"not-an-index": {}}, {"99999": {}}, ["invalid"]):
            with self.subTest(rows=rows):
                record = event()
                record["windows"] = rows
                record["_ce_transport"] = {"version": 1, "empty": cases}
                client = MemoryFirebase({"remote-key": record})
                returned = client.recent()[0]
                self.assertEqual(returned["event_id"], record["event_id"])
                self.assertNotIn("_ce_transport", returned)
                self.assertEqual(normalize_event(returned)["status"], "no_target_detected")
        for entries in (None, "invalid", {}, 1, [None, [], "invalid"]):
            with self.subTest(entries=entries):
                result = _decode_event({"_ce_transport": {"version": 1, "empty": entries}}, "key")
                self.assertEqual(result, {"event_id": "key"})

    def test_hints_do_not_overwrite_real_data(self):
        result = _decode_event({"events": [{"label": "Cough"}],
                                "_ce_transport": {"version": 1, "empty": [{"path": "events", "kind": "array"}]}}, "key")
        self.assertEqual(result["events"], [{"label": "Cough"}])

    def test_legacy_keys_remain_usable_without_fabricated_empty_arrays(self):
        client = MemoryFirebase({"legacy-push-key": {"sound_type": "Coughing", "confidence": .8}})
        result = client.recent()[0]
        self.assertEqual(result["event_id"], "legacy-push-key")
        self.assertNotIn("events", result)
        self.assertEqual(normalize_event(result)["model_id"], "legacy_unverified")

    def test_key_order_tracks_utc_time_and_equivalent_offsets_deduplicate(self):
        client = MemoryFirebase()
        late = client.publish(event(event_id="a", timestamp="2026-10-11T12:00:00+00:00"))
        early = client.publish(event(event_id="z", timestamp="2026-10-11T10:00:00+00:00"))
        self.assertLess(early, late)
        self.assertEqual(client.publish(event(event_id="a", timestamp="2026-10-11T17:30:00+05:30")), late)
        self.assertEqual(client.recent(limit=1)[0]["event_id"], "a")
        self.assertEqual(client.calls[-1][2], {"orderBy": json.dumps("$key"), "limitToLast": 1})

    def test_explicit_stable_identity_and_timestamp_are_required_before_requests(self):
        client = MemoryFirebase()
        for updates in ({"event_id": ""}, {"event_id": None}, {"event_id": "x" * 129},
                        {"timestamp": ""}, {"timestamp": None}, {"timestamp": "tomorrow"}):
            record = event()
            record.update(updates)
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                client.publish(record)
        self.assertEqual(client.calls, [])

    def test_publish_sanitizes_private_data_and_writes_stay_opt_in(self):
        original = event()
        original.update(raw_audio="private", patient_name="private")
        client = MemoryFirebase()
        _, returned = client.publish_verified(original)
        self.assertNotIn("raw_audio", returned)
        self.assertNotIn("patient_name", returned)
        disabled = MemoryFirebase(writes=False)
        with self.assertRaises(FirebaseError):
            disabled.publish(event())
        self.assertEqual(disabled.calls, [])


if __name__ == "__main__":
    unittest.main()
