"""Saved backend payloads -> dashboard JavaScript, without loading any model.

Run with Node on PATH or set CE_FRONTEND_NODE to a Node executable. The normal
Python suite skips these cross-runtime checks when Node is not installed.
"""
import json
import os
from http.server import ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from clinical_ears.episodes import summarize_events
from dashboard.events import EventStore
from dashboard.firebase import FirebaseClient, FirebaseConfig
from dashboard.server import Dashboard, Predictor, handler_class


ROOT = Path(__file__).resolve().parents[1]
NODE = os.environ.get("CE_FRONTEND_NODE") or shutil.which("node")


def mixed_record():
    """Two repeated cough bouts, an invalid gap, another cough, one sneeze."""
    labels = ["Coughing_Audios", None, "Coughing_Audios", None,
              "Coughing_Audios", "Sneezing_Audios", "Sneezing_Audios", None]
    windows = []
    for index, label in enumerate(labels):
        status = "target_detected" if label else "no_target_detected"
        state = "target_activity" if label else "quiet" if index == 1 else "background"
        if index == 3:
            status, state = "stream_unavailable", "unavailable"
        windows.append(dict(start_seconds=index, end_seconds=index + 1,
                            context_start_seconds=max(0, index - 1),
                            context_end_seconds=min(8, index + 2),
                            status=status, audio_state=state, label=label,
                            score=.9 if label else 0, experimental=True))
    events, episodes = summarize_events(windows)
    return dict(status="target_detected", label="Coughing_Audios",
                event_id="contract-mixed", timestamp="2026-10-11T08:00:00Z",
                model_id="contract-model", analysis_version=2, duration_seconds=8,
                quality="partial_invalid", warnings=["One invalid audio cell was excluded."],
                windows=windows, events=events, episodes=episodes,
                summary={"unavailable_seconds": 1, "quiet_seconds": 1,
                         "background_seconds": 1, "target_activity_seconds": 5},
                pretrained_context_scores={"Snoring": .99},
                speech={"status": "unavailable", "reason": "No optional model",
                        "transcript": "private text must be removed"},
                capabilities=[{"label": "Coughing", "class_name": "Coughing_Audios",
                               "status": "experimental", "method": "Trained classifier"}],
                temporal={"count_unit": "Acoustic bouts", "resolution_seconds": 1,
                          "context_seconds": 3, "repeat_gap_seconds": 10,
                          "sustained_seconds": 4},
                source="/private/recording.wav", patient_name="Never retained")


@unittest.skipUnless(NODE, "Frontend contract checks need Node or CE_FRONTEND_NODE")
class FrontendContractTests(unittest.TestCase):
    def persist(self, record):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            uploads = []

            def fixture_predictor(path):
                uploads.append(path)
                self.assertEqual(path.read_bytes(), b"fixture, not patient audio")
                return [record]

            app = Dashboard(root, fixture_predictor, root / "models/contract-model",
                            FirebaseClient(FirebaseConfig()))
            returned = app.predict(b"fixture, not patient audio", "CONTRACT-DEVICE")[0]
            stored = EventStore(app.store.path).recent()[0]
            self.assertEqual(returned, stored)
            self.assertFalse(uploads[0].exists())
            return stored

    def analyze(self, record, options=None):
        script = """
const fs = require('node:fs');
const analytics = require(process.argv[1]);
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(analytics.analyze(input.record, input.options)));
"""
        completed = subprocess.run(
            [NODE, "-e", script, str(ROOT / "dashboard/analytics.js")],
            input=json.dumps({"record": record, "options": options or {}}),
            text=True, capture_output=True, timeout=10, check=True,
        )
        return json.loads(completed.stdout)

    def test_partition_cells_preserve_backend_bouts_and_exclude_invalid_gap(self):
        saved = self.persist(mixed_record())
        analysis = self.analyze(saved)
        sounds = {item["label"]: item for item in analysis["sounds"]}
        self.assertEqual(analysis["observedSeconds"], 7)
        self.assertEqual(analysis["unavailableSeconds"], 1)
        self.assertEqual(analysis["activeSeconds"], 5)
        self.assertEqual(analysis["regionCount"], 4)
        self.assertEqual(analysis["repeatedCount"], 1)
        self.assertEqual(sounds["Coughing_Audios"]["regionCount"], 3)
        self.assertEqual(sounds["Coughing_Audios"]["groupCount"], 2)
        self.assertEqual(sounds["Coughing_Audios"]["activeSeconds"], 3)
        self.assertAlmostEqual(sounds["Coughing_Audios"]["ratePerMinute"], 180 / 7)
        self.assertEqual(sounds["Sneezing_Audios"]["longestRegionSeconds"], 2)
        self.assertNotIn("Snoring", sounds)
        self.assertNotIn("source", saved)
        self.assertNotIn("patient_name", saved)
        self.assertNotIn("transcript", saved["help_detection"])
        self.assertEqual(saved["quality"], "partial_invalid")
        self.assertEqual(saved["warnings"], ["One invalid audio cell was excluded."])

    def test_capture_start_splits_midnight_with_partial_hour_denominators(self):
        analysis = self.analyze(self.persist(mixed_record()), {
            "recordingStart": "2026-10-11T23:59:58+05:30", "timeZone": "Asia/Kolkata"})
        self.assertTrue(analysis["clock"]["enabled"])
        before, after = analysis["hourly"][23], analysis["hourly"][0]
        self.assertEqual((before["observedSeconds"], after["observedSeconds"]), (2, 5))
        self.assertEqual((before["activeSeconds"], after["activeSeconds"]), (1, 4))
        self.assertEqual((before["regionStarts"], after["regionStarts"]), (1, 3))
        self.assertEqual(after["ratePerMinute"], 36)
        self.assertEqual(before["dates"], ["2026-10-11"])
        self.assertEqual(after["dates"], ["2026-10-12"])
        self.assertIsNone(analysis["hourly"][1]["observedSeconds"])
        self.assertIsNone(analysis["hourly"][1]["activeSeconds"])

    def test_processing_timestamp_never_supplies_capture_time(self):
        analysis = self.analyze(self.persist(mixed_record()))
        self.assertFalse(analysis["clock"]["enabled"])
        self.assertTrue(all(item["observedSeconds"] is None for item in analysis["hourly"]))

    def test_context_scores_do_not_create_accepted_snoring_events(self):
        record = dict(status="no_target_detected", reason="silence", analysis_version=2,
                      duration_seconds=8, events=[], episodes=[],
                      pretrained_context_scores={"Snoring": .999},
                      windows=[dict(status="no_target_detected", audio_state="quiet",
                                    start_seconds=0, end_seconds=8)])
        analysis = self.analyze(self.persist(record))
        self.assertEqual(analysis["observedSeconds"], 8)
        self.assertEqual(analysis["regionCount"], 0)
        self.assertEqual(analysis["activeSeconds"], 0)
        self.assertEqual(analysis["sounds"], [])

    def test_legacy_stream_window_keeps_region_counts_unknown(self):
        record = dict(status="target_detected", label="Coughing_Audios", score=.9,
                      start_seconds=10, end_seconds=12)
        analysis = self.analyze(self.persist(record))
        self.assertEqual(analysis["observedSeconds"], 2)
        self.assertIsNone(analysis["regionCount"])
        self.assertIsNone(analysis["sounds"][0]["regionCount"])
        self.assertIsNone(analysis["sounds"][0]["ratePerMinute"])

    def test_imported_region_cannot_fill_an_unavailable_audio_gap(self):
        record = dict(status="target_detected", label="Coughing_Audios", analysis_version=2,
                      duration_seconds=3, events=[dict(label="Coughing_Audios",
                      start_seconds=0, end_seconds=3, score=.9)], episodes=[], windows=[
                          dict(status="target_detected", label="Coughing_Audios",
                               start_seconds=0, end_seconds=1),
                          dict(status="stream_unavailable", start_seconds=1, end_seconds=2),
                          dict(status="target_detected", label="Coughing_Audios",
                               start_seconds=2, end_seconds=3)])
        analysis = self.analyze(self.persist(record))
        sound = analysis["sounds"][0]
        self.assertEqual(analysis["observedSeconds"], 2)
        self.assertEqual(analysis["activeSeconds"], 2)
        self.assertEqual(sound["activeSeconds"], 2)
        self.assertIsNone(sound["longestRegionSeconds"])
        self.assertIsNone(sound["ratePerMinute"])

    def test_wholly_unavailable_recording_has_zero_coverage_unknown_activity(self):
        record = dict(status="stream_unavailable", analysis_version=2, duration_seconds=3,
                      events=[], episodes=[], windows=[dict(status="stream_unavailable",
                      start_seconds=0, end_seconds=3)])
        analysis = self.analyze(self.persist(record), {
            "recordingStart": "2026-10-11T23:00:00+05:30", "timeZone": "Asia/Kolkata"})
        self.assertEqual(analysis["observedSeconds"], 0)
        self.assertEqual(analysis["coveragePercent"], 0)
        self.assertIsNone(analysis["activeSeconds"])
        self.assertTrue(all(item["activeSeconds"] is None for item in analysis["hourly"]))


class ModelSelectionContractTests(unittest.TestCase):
    """Real HTTP model selection with the costly predictor call replaced."""
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.calls = []
        for name, classes in (("nonverbal-v1", ["Coughing_Audios", "background"]),
                              ("extended-v2", ["Coughing_Audios", "Moaning_Audios", "background"])):
            model = self.root / "models" / name
            model.mkdir(parents=True)
            (model / "metadata.json").write_text(json.dumps({"classes": classes}))

        calls = self.calls

        def fake_predict(predictor, audio):
            calls.append(predictor.model_dir.name)
            self.assertEqual(Path(audio).read_bytes(), b"fixture audio bytes")
            return [dict(status="target_detected", label="Coughing_Audios", score=.9,
                         model_id="untrusted-predictor-model", duration_seconds=1,
                         events=[dict(label="Coughing_Audios", start_seconds=0, end_seconds=1)])]

        self.patch = patch.object(Predictor, "__call__", fake_predict)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        model = self.root / "models/nonverbal-v1"
        self.app = Dashboard(self.root, Predictor(self.root, model, self.root / "unused-backbone"),
                             model, FirebaseClient(FirebaseConfig()))
        self.app.speech_status = {"status": "disabled", "reason": "Test fixture"}
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_class(self.app))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.directory.cleanup()

    def post(self, choice=None):
        headers = {"Origin": self.url, "X-CE-Token": self.app.token,
                   "X-Device-ID": "TEST-FIXTURE"}
        if choice is not None:
            headers["X-CE-Model"] = choice
        request = Request(self.url + "/api/predict", data=b"fixture audio bytes", headers=headers)
        with urlopen(request, timeout=3) as response:
            return json.loads(response.read())["events"][0]

    def test_status_preserves_stable_default_and_labels_expanded_choice(self):
        with urlopen(self.url + "/api/status", timeout=3) as response:
            status = json.loads(response.read())
        choices = {row["id"]: row for row in status["available_models"]}
        self.assertEqual(status["default_model"], "stable")
        self.assertEqual(status["model"]["id"], "nonverbal-v1")
        self.assertEqual(choices["extended"]["model_id"], "extended-v2")
        self.assertIn("experimental", choices["extended"]["label"].lower())
        self.assertIn("Moaning_Audios", choices["extended"]["classes"])
        self.assertNotIn("Moaning_Audios", choices["stable"]["classes"])
        self.assertEqual(self.calls, [])

    def test_default_and_explicit_extended_header_select_and_persist_actual_model(self):
        stable = self.post()
        extended = self.post("extended")
        self.assertEqual(self.calls, ["nonverbal-v1", "extended-v2"])
        self.assertEqual(stable["model_id"], "nonverbal-v1")
        self.assertEqual(extended["model_id"], "extended-v2")
        self.assertEqual([item["model_id"] for item in EventStore(self.app.store.path).recent()],
                         ["extended-v2", "nonverbal-v1"])

    def test_unknown_model_id_is_rejected_before_inference(self):
        with self.assertRaises(HTTPError) as error:
            self.post("../not-a-model")
        self.assertEqual(error.exception.code, 400)
        self.assertEqual(self.calls, [])
        self.assertEqual(self.app.store.recent(), [])


if __name__ == "__main__":
    unittest.main()
