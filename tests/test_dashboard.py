"""Dashboard contract tests with a local REST fixture, never a live database."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import hashlib
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit
from urllib.request import Request, urlopen

from dashboard.events import EventStore, normalize_event
from dashboard.firebase import FirebaseClient, FirebaseConfig, FirebaseError
from dashboard.server import Dashboard, capabilities, handler_class, selected_model


class EventsTests(unittest.TestCase):
    def test_silence_never_becomes_sound(self):
        event = normalize_event({"status": "no_target_detected", "reason": "silence", "label": "Coughing_Audios"})
        self.assertIsNone(event["label"])
        self.assertIsNone(event["score"])
        self.assertFalse(event["probability_calibrated"])

    def test_legacy_detection_is_explicitly_unverified(self):
        event = normalize_event({"sound_type": "Coughing", "confidence": .7, "timestamp": "2025-11-13T15:30:45"})
        self.assertEqual(event["model_id"], "legacy_unverified")
        self.assertEqual(event["timestamp"], "2025-11-13T15:30:45+00:00")

    def test_invalid_event_rejected(self):
        for record in ({"status": "fake"}, {"status": "target_detected"},
                       {"status": "uncertain", "score": float("nan")},
                       {"status": "uncertain", "score": True},
                       {"status": "uncertain", "device_id": "../patient"},
                       {"status": "uncertain", "timestamp": "yesterday"}):
            with self.subTest(record=record), self.assertRaises(ValueError):
                normalize_event(record)

    def test_private_fields_are_not_copied(self):
        event = normalize_event({"status": "uncertain", "source": "/private/recording.wav", "Patient Name": "Example", "audio": "raw"})
        self.assertFalse({"source", "Patient Name", "audio"} & event.keys())

    def test_local_store_is_bounded_and_persists(self):
        with tempfile.TemporaryDirectory() as directory:
            store = EventStore(Path(directory)/"events.json", limit=2)
            for number in range(3):
                store.append({"status": "uncertain", "event_id": str(number)})
            self.assertEqual([r["event_id"] for r in store.recent()], ["2", "1"])
            self.assertEqual(len(EventStore(store.path).recent()), 2)

    def test_failed_storage_does_not_create_phantom_result(self):
        with tempfile.TemporaryDirectory() as directory:
            store = EventStore(Path(directory)/"events.json")
            store.append({"status": "uncertain", "event_id": "saved"})
            with patch.object(Path, "replace", side_effect=OSError("Disk write failed")):
                with self.assertRaises(OSError):
                    store.append({"status": "uncertain", "event_id": "unsaved"})
            self.assertEqual([event["event_id"] for event in store.recent()], ["saved"])
            self.assertEqual([event["event_id"] for event in EventStore(store.path).recent()], ["saved"])

    def test_analysis_retains_timing_but_drops_private_nested_fields(self):
        event = normalize_event({"status": "target_detected", "label": "cough", "analysis_version": 2,
            "duration_seconds": 21, "audio_state": "mixed", "events": [
                {"label": "cough", "start_seconds": 1, "end_seconds": 2, "score": .9,
                 "experimental": True, "source": "trained_head", "patient_name": "Example", "audio": "bytes"},
                {"label": "sneeze", "start_seconds": 8, "end_seconds": 9, "score": float("nan"), "source": "/private/audio.wav"}],
            "episodes": [{"label": "cough", "kind": "repeated", "event_count": 3, "start_seconds": 1, "end_seconds": 8}],
            "help_calls": [{"phrase": "help", "start_seconds": 12, "end_seconds": 13, "transcript": "private speech"}],
            "help_detection": {"status": "complete", "transcript": "private speech"},
            "summary": {"event_count": 2, "raw_audio": "bytes"}})
        self.assertEqual(event["schema_version"], 2)
        self.assertEqual(event["events"][0]["source"], "trained_head")
        self.assertTrue(event["events"][0]["experimental"])
        self.assertNotIn("patient_name", event["events"][0])
        self.assertNotIn("audio", event["events"][0])
        self.assertNotIn("source", event["events"][1])
        self.assertNotIn("score", event["events"][1])
        self.assertEqual(event["episodes"][0]["kind"], "repeated")
        self.assertNotIn("transcript", event["help_calls"][0])
        self.assertNotIn("transcript", event["help_detection"])
        self.assertEqual(event["summary"], {"event_count": 2})

    def test_background_and_quiet_remain_distinct(self):
        quiet = normalize_event({"status": "no_target_detected", "reason": "silence", "audio_state": "quiet"})
        background = normalize_event({"status": "no_target_detected", "reason": "background", "audio_state": "background"})
        self.assertNotEqual(quiet["audio_state"], background["audio_state"])
        self.assertIsNone(background["label"])

    def test_analysis_arrays_are_bounded(self):
        event = normalize_event({"status": "uncertain", "events": [{"label": "cough"}] * 2000,
                                 "episodes": [{"kind": "repeated"}] * 1000})
        self.assertEqual(len(event["events"]), 1200)
        self.assertEqual(len(event["episodes"]), 400)

    def test_pretrained_context_is_separate_from_accepted_events(self):
        event = normalize_event({"status": "no_target_detected", "reason": "trained_background_class",
                                 "pretrained_context_scores": {"Wheeze": .95, "Fan": .8, "invalid": float("inf")},
                                 "events": [], "episodes": [], "windows": [{"status": "no_target_detected",
                                 "pretrained_context_scores": {"Wheeze": .95, "invalid": True}}]})
        self.assertIsNone(event["label"])
        self.assertEqual(event["events"], [])
        self.assertEqual(event["episodes"], [])
        self.assertEqual(event["pretrained_context_scores"], {"Wheeze": .95, "Fan": .8})
        self.assertEqual(event["windows"][0]["pretrained_context_scores"], {"Wheeze": .95})

    def test_temporal_and_speech_runtime_schema_survives_persistence(self):
        record = {"status": "no_target_detected", "audio_state": "background", "reason": "trained_background_class",
                  "speech": {"status": "unavailable", "reason": "Model missing", "transcript": "private"},
                  "temporal": {"status": "experimental", "repeat_gap_seconds": 10, "count_unit": "Acoustic bouts"},
                  "windows": [{"status": "no_target_detected", "audio_state": "background",
                               "start_seconds": 1, "end_seconds": 2, "context_start_seconds": 0, "context_end_seconds": 3}],
                  "summary": {"background_seconds": 1, "patient_age": 60}}
        with tempfile.TemporaryDirectory() as directory:
            store = EventStore(Path(directory)/"events.json")
            store.append(record)
            saved = EventStore(store.path).recent()[0]
        self.assertEqual(saved["help_detection"]["status"], "unavailable")
        self.assertNotIn("transcript", saved["help_detection"])
        self.assertEqual(saved["temporal"]["repeat_gap_seconds"], 10)
        self.assertEqual(saved["windows"][0]["audio_state"], "background")
        self.assertEqual(saved["windows"][0]["context_end_seconds"], 3)
        self.assertEqual(saved["summary"], {"background_seconds": 1})

    def test_capability_status_tracks_explicit_model_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root/"models").mkdir()
            (root/"models/capabilities.json").write_text(json.dumps({"capabilities": [
                {"label": "Cough", "class_name": "Coughing_Audios", "status": "experimental"},
                {"label": "Moan", "class_name": "Moaning_Audios", "status": "experimental"}]}))
            rows = capabilities(root, {"classes": ["Coughing_Audios"]})
        self.assertEqual(rows[0]["status"], "experimental")
        self.assertEqual(rows[1]["status"], "not_in_selected_model")

    def test_active_model_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root/"models").mkdir()
            (root/"models/candidate").mkdir()
            (root/"models/candidate/metadata.json").write_text("{}")
            (root/"models/active.json").write_text(json.dumps({"directory": "models/candidate", "metadata_sha256": hashlib.sha256(b"{}").hexdigest()}))
            self.assertEqual(selected_model(root), (root/"models/candidate").resolve())


class ConfigTests(unittest.TestCase):
    def test_production_url_must_be_firebase_https(self):
        for url in ("http://abc.firebaseio.com", "https://example.org", "https://abc.firebaseio.com/path",
                    "https://abc.firebaseio.com?auth=secret", "https://name:secret@abc.firebaseio.com"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                FirebaseConfig(mode="production", database_url=url)

    def test_emulator_must_be_local_and_demo_namespace(self):
        for url, namespace in (("http://example.org", "demo-ce"), ("http://127.0.0.1:9000", "clinical-ears")):
            with self.assertRaises(ValueError):
                FirebaseConfig(mode="emulator", database_url=url, namespace=namespace)

    def test_writes_are_scoped_and_disabled_by_default(self):
        self.assertFalse(FirebaseConfig().writes)
        with self.assertRaises(ValueError):
            FirebaseConfig(path="detections", writes=True)
        with self.assertRaises(FirebaseError):
            FirebaseClient(FirebaseConfig()).publish({})
        self.assertEqual(FirebaseConfig().path, "clinical_ears_v2/events")
        self.assertEqual(FirebaseConfig(path="clinical_ears_v1/events").path, "clinical_ears_v1/events")
        with self.assertRaises(ValueError):
            FirebaseConfig(path="clinical_ears_v1/events", writes=True)


class DashboardRoundTripTests(unittest.TestCase):
    """Exercise browser API -> predictor -> store -> REST -> visible event API."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.remote_events = {}
        self.requests = []
        owner = self

        class Fixture(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                owner.requests.append(("GET", self.path))
                self.send_response(200); self.end_headers()
                self.wfile.write(json.dumps(owner.remote_events or None).encode())

            def do_POST(self):
                owner.requests.append(("POST", self.path))
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.remote_events["fixture-event"] = data
                self.send_response(200); self.end_headers()
                self.wfile.write(b'{"name":"fixture-event"}')

        self.rest = ThreadingHTTPServer(("127.0.0.1", 0), Fixture)
        self.rest_thread = threading.Thread(target=self.rest.serve_forever, daemon=True); self.rest_thread.start()
        config = FirebaseConfig(mode="emulator", database_url=f"http://127.0.0.1:{self.rest.server_port}",
                                namespace="demo-clinical-ears", writes=True)
        self.upload_paths = []

        def predictor(path):
            self.upload_paths.append(path)
            self.assertEqual(path.read_bytes(), b"fixture-wave-bytes")
            return [{"status": "no_target_detected", "reason": "silence", "source": str(path)}]

        self.app = Dashboard(self.root, predictor, self.root/"models/test", FirebaseClient(config))
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_class(self.app))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True); self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join()
        self.rest.shutdown(); self.rest.server_close(); self.rest_thread.join()
        self.tmp.cleanup()

    def call(self, path, data=None, token=True, origin=None):
        headers = {"Origin": origin or self.url}
        if token:
            headers["X-CE-Token"] = self.app.token
        request = Request(self.url+path, data=data, headers=headers)
        with urlopen(request, timeout=3) as response:
            return json.loads(response.read())

    def test_browser_predict_firebase_round_trip(self):
        predicted = self.call("/api/predict", b"fixture-wave-bytes")["events"][0]
        self.assertEqual(predicted["status"], "no_target_detected")
        self.assertIsNone(predicted["label"])
        self.assertFalse(self.upload_paths[0].exists())
        self.assertEqual(self.remote_events, {})  # Prediction does not auto-upload.
        saved = self.call("/api/publish", json.dumps({"event_id": predicted["event_id"]}).encode())
        self.assertTrue(saved["saved"])
        response = self.call("/api/events")
        self.assertEqual(response["connection"]["state"], "connected")
        self.assertEqual(response["firebase"][0]["status"], "no_target_detected")
        self.assertNotIn("source", self.remote_events["fixture-event"])
        query = parse_qs(urlsplit(self.requests[-1][1]).query)
        self.assertEqual(query["limitToLast"], ["200"])
        self.assertEqual(query["ns"], ["demo-clinical-ears"])
        self.assertEqual(query["orderBy"], ['"$key"'])

    def test_empty_database_is_connected_with_no_mock_events(self):
        response = self.call("/api/events")
        self.assertEqual(response["connection"]["state"], "connected")
        self.assertEqual(response["firebase"], [])
        self.assertEqual(response["local"], [])

    def test_reject_cross_site_or_missing_token(self):
        for token, origin in ((False, self.url), (True, "https://example.com")):
            with self.assertRaises(HTTPError) as context:
                self.call("/api/predict", b"fixture-wave-bytes", token, origin)
            self.assertEqual(context.exception.code, 403)
        self.assertEqual(self.upload_paths, [])

    def test_reject_rebinding_host(self):
        request = Request(self.url+"/api/status", headers={"Host": "evil.example"})
        with self.assertRaises(HTTPError) as context:
            urlopen(request)
        self.assertEqual(context.exception.code, 403)

    def test_bundled_font_is_served_with_its_mime_and_exact_bytes(self):
        with urlopen(self.url + "/fonts/SourceSans3VF-Upright.woff2", timeout=3) as response:
            self.assertEqual(response.headers.get_content_type(), "font/woff2")
            self.assertEqual(hashlib.sha256(response.read()).hexdigest(),
                             "5f16566f7a40d39b339ad26be151fa5a1ab1f0c2574c7a2e619765584a1acbd8")

    def test_no_arbitrary_file_serving(self):
        with self.assertRaises(HTTPError) as context:
            self.call("/../../AGENTS.md")
        self.assertEqual(context.exception.code, 404)

    def test_predictor_failure_removes_temporary_audio(self):
        def fail(path):
            self.upload_paths.append(path)
            raise ValueError("Model unavailable")
        self.app.predictor = fail
        with self.assertRaises(HTTPError):
            self.call("/api/predict", b"fixture-wave-bytes")
        self.assertFalse(self.upload_paths[-1].exists())
        self.assertEqual(self.app.store.recent(), [])
        self.assertFalse(self.app.predict_lock.locked())

    def test_write_disabled_cannot_publish(self):
        self.app.firebase = FirebaseClient(FirebaseConfig(mode="emulator", database_url=f"http://127.0.0.1:{self.rest.server_port}", namespace="demo-clinical-ears"))
        event = self.call("/api/predict", b"fixture-wave-bytes")["events"][0]
        with self.assertRaises(HTTPError):
            self.call("/api/publish", json.dumps({"event_id": event["event_id"]}).encode())
        self.assertEqual(self.remote_events, {})

    def test_bad_firebase_rows_are_skipped(self):
        self.remote_events = {"invalid": {"status": "unknown"}, "quiet": {"status": "no_target_detected", "reason": "silence"}}
        response = self.call("/api/events")
        self.assertEqual(len(response["firebase"]), 1)
        self.assertEqual(response["connection"]["skipped_invalid_events"], 1)


if __name__ == "__main__":
    unittest.main()
