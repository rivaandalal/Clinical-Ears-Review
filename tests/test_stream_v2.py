"""Exercise files and local WebSockets using a fake head, never live microphones."""
import asyncio
import contextlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import websockets

from clinical_ears import runtime as app
from clinical_ears.core import DecisionConfig


class FakeBackend:
    def __init__(self, scores=(0.8, 0.2), delay=0):
        self.scores = scores
        self.delay = delay
        self.calls = []
        self.loaded = False

    def load(self):
        self.loaded = True

    def predict(self, audio, sample_rate):
        self.calls.append((audio.copy(), sample_rate))
        if self.delay:
            time.sleep(self.delay)
        return self.scores, ["cough", "wheeze"]


def tone(seconds=1, rate=1000):
    return (0.1 * np.sin(2 * np.pi * 100 * np.arange(round(seconds * rate)) / rate)).astype(np.float32)


def pcm(seconds=1, rate=1000):
    return (tone(seconds, rate) * 32767).astype("<i2").tobytes()


class FileIntegrationTests(unittest.TestCase):
    def test_silent_cli_file_needs_no_model_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "silence.wav"
            sf.write(path, np.zeros(16000), 16000, subtype="PCM_16")
            completed = subprocess.run(
                [sys.executable, "-m", "clinical_ears.runtime", "predict", str(path), "--hop", "1"],
                text=True, capture_output=True, timeout=20,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        records = [json.loads(line) for line in completed.stdout.splitlines()]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["status"], "no_target_detected")
        self.assertEqual(records[0]["scores"], {})

    def test_file_windows_are_bounded_and_keep_timestamps(self):
        backend, records = FakeBackend(), []
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "signal.wav"
            sf.write(path, tone(5), 1000, subtype="PCM_16")
            args = app.parser().parse_args(["predict", str(path), "--window", "1", "--hop", ".5"])
            with patch.object(app, "settings", return_value=(backend, DecisionConfig())), \
                    patch.object(app, "emit", side_effect=lambda record, output=None: records.append(record)):
                app.predict_file(args)
        self.assertEqual(len(backend.calls), 9)
        self.assertTrue(all(len(audio) == 1000 for audio, rate in backend.calls))
        self.assertEqual([row["start_seconds"] for row in records], [index / 2 for index in range(9)])
        self.assertEqual(records[-1]["end_seconds"], 5)
        self.assertTrue(all(row["status"] == "target_detected" for row in records))

    def test_low_scores_are_rejected_by_the_file_and_stream_shared_path(self):
        backend = FakeBackend(scores=(0.55, 0.45))
        decision = app.classify(tone(), 1000, backend, DecisionConfig())
        self.assertEqual(decision["status"], "uncertain")
        self.assertEqual(decision["scores"], {"cough": 0.55, "wheeze": 0.45})

    def test_silence_and_short_audio_skip_inference(self):
        backend = FakeBackend()
        quiet = app.classify(np.zeros(1000), 1000, backend, DecisionConfig())
        short = app.classify(tone(.2), 1000, backend, DecisionConfig())
        self.assertEqual(quiet["status"], "no_target_detected")
        self.assertEqual(short["status"], "uncertain")
        self.assertEqual(backend.calls, [])


class StreamIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def run_stream(self, handler, backend=None, seconds=.2, stall=.4):
        backend = backend or FakeBackend()
        records = []
        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            args = app.parser().parse_args([
                "stream", "--url", f"ws://127.0.0.1:{port}", "--sample-rate", "1000",
                "--window", "1", "--hop", "1", "--seconds", str(seconds), "--stall-seconds", str(stall),
            ])
            with patch.object(app, "settings", return_value=(backend, DecisionConfig())), \
                    patch.object(app, "emit", side_effect=lambda record, output=None: records.append(record)):
                await asyncio.wait_for(app.monitor(args), timeout=3)
        return records, backend

    async def test_fragmented_pcm_is_classified_once_without_changing_samples(self):
        payload = pcm()

        async def sender(socket):
            await socket.send(payload[:1])
            await socket.send(payload[1:751])
            await socket.send(payload[751:])
            await socket.wait_closed()

        records, backend = await self.run_stream(sender)
        detected = [record for record in records if record["status"] == "target_detected"]
        self.assertEqual(len(detected), 1)
        self.assertEqual(detected[0]["start_seconds"], 0)
        self.assertEqual(detected[0]["end_seconds"], 1)
        self.assertTrue(backend.loaded)
        np.testing.assert_array_equal(backend.calls[0][0], np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768)

    async def test_text_metadata_cannot_keep_a_missing_audio_stream_healthy(self):
        async def sender(socket):
            with contextlib.suppress(websockets.exceptions.ConnectionClosed):
                for _ in range(30):
                    await socket.send('{"connected": true}')
                    await asyncio.sleep(.01)

        records, backend = await self.run_stream(sender, stall=.06)
        self.assertTrue(any(row.get("reason") == "no_binary_audio_packets" for row in records))
        self.assertFalse(any(row["status"] == "no_target_detected" for row in records))
        self.assertEqual(backend.calls, [])

    async def test_connection_with_no_packets_is_unavailable_not_silence(self):
        async def sender(socket):
            await socket.wait_closed()

        records, backend = await self.run_stream(sender, stall=.04)
        self.assertTrue(any(row.get("reason") == "no_audio_packets" for row in records))
        self.assertFalse(any(row["status"] == "no_target_detected" for row in records))
        self.assertEqual(backend.calls, [])

    async def test_backlog_invalidates_results_already_in_flight(self):
        started_predicting = asyncio.Event()
        backend = FakeBackend(delay=.12)
        original_predict = backend.predict
        loop = asyncio.get_running_loop()

        def predict(audio, rate):
            loop.call_soon_threadsafe(started_predicting.set)
            return original_predict(audio, rate)

        backend.predict = predict

        async def sender(socket):
            await socket.send(pcm())
            await started_predicting.wait()
            # Three new windows exceed the two-item pending queue.
            await socket.send(pcm(3))
            await socket.wait_closed()

        records, _ = await self.run_stream(sender, backend=backend)
        self.assertTrue(any(row.get("reason") == "inference_backlog_audio_gap" for row in records))
        self.assertFalse(any(row["status"] == "target_detected" for row in records))

    async def test_pressure_stop_closes_continuous_stream_and_discards_pending_audio(self):
        backend = FakeBackend()
        records = []
        socket_closed = asyncio.Event()

        async def sender(socket):
            # Two pending windows also exercise queue draining/task_done on stop.
            await socket.send(pcm(2))
            await socket.wait_closed()
            socket_closed.set()

        async with websockets.serve(sender, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            args = app.parser().parse_args([
                "stream", "--url", f"ws://127.0.0.1:{port}", "--sample-rate", "1000",
                "--window", "1", "--hop", "1", "--seconds", "0", "--stall-seconds", "60",
            ])
            args.guard_resources = True
            with patch.object(app, "settings", return_value=(backend, DecisionConfig())), \
                 patch.object(app, "emit", side_effect=lambda record, output=None: records.append(record)), \
                 patch("clinical_ears.resources.guard", side_effect=RuntimeError("Memory pressure is warning")), \
                 self.assertRaisesRegex(RuntimeError, "Memory pressure is warning"):
                # The indefinite session must finish well before its stall timeout.
                await asyncio.wait_for(app.monitor(args), timeout=2)
            await asyncio.wait_for(socket_closed.wait(), timeout=1)
        self.assertTrue(backend.loaded)
        self.assertEqual(backend.calls, [])
        self.assertTrue(any(record.get("reason", "").startswith("resource_stop:") for record in records))
        self.assertEqual(records[-1], {"status": "monitoring_stopped", "reason": "resource_stop"})


if __name__ == "__main__":
    unittest.main()
