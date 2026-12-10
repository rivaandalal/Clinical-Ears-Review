"""Real local WebSocket regression checks; no microphone or model required."""
import asyncio
import json
from pathlib import Path
import struct
import tempfile
import unittest
import wave

from scripts.record_esp32 import collect, safe_endpoint, validate_options


class OptionTests(unittest.TestCase):
    def test_confirmation_is_required_to_write(self):
        with self.assertRaisesRegex(ValueError, "requires --output"):
            validate_options("ws://localhost:81", 20, 16000, None, True)

    def test_duration_and_format_assumptions_are_bounded(self):
        for duration in (0, -1, 121, float("nan"), float("inf")):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                validate_options("ws://localhost:81", duration, 16000, None, False)
        with self.assertRaises(ValueError):
            validate_options("https://localhost", 20, 16000, None, False)

    def test_existing_wav_and_sidecar_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "original.wav"
            output.write_bytes(b"preserved")
            with self.assertRaises(FileExistsError):
                validate_options("ws://localhost:81", 20, 16000, output, True)
            self.assertEqual(output.read_bytes(), b"preserved")
            output.unlink()
            output.with_suffix(".wav.json").write_text("preserved metadata")
            with self.assertRaises(FileExistsError):
                validate_options("ws://localhost:81", 20, 16000, output, True)
            self.assertFalse(output.exists())

    def test_endpoint_metadata_omits_credentials_and_tokens(self):
        self.assertEqual(safe_endpoint("ws://name:secret@localhost:81/audio?token=private"), "ws://localhost:81/audio")


class RecorderTests(unittest.IsolatedAsyncioTestCase):
    async def session(self, messages, output, confirmed=True, seconds=0.2, sample_rate=16000,
                      stall_seconds=0.1, gap_seconds=0.05, linger=0):
        from websockets.asyncio.server import serve
        async def handler(socket):
            for delay, data in messages:
                if delay:
                    await asyncio.sleep(delay)
                await socket.send(data)
            if linger:
                await asyncio.sleep(linger)
        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            return await collect(f"ws://127.0.0.1:{port}", seconds, sample_rate, output, confirmed,
                                 stall_seconds=stall_seconds, gap_seconds=gap_seconds)

    async def test_probe_counts_packets_without_writing_or_claiming_format(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "probe.wav"
            report = await self.session([(0, b"abcd"), (0, "untrusted metadata"), (0, b"xyz")], output, False)
            self.assertEqual(report["mode"], "probe")
            self.assertEqual(report["packet_stats"]["binary_bytes"], 7)
            self.assertEqual(report["packet_stats"]["binary_packets"], 2)
            self.assertEqual(report["packet_stats"]["text_packets"], 1)
            self.assertFalse(report["format_verified_by_tool"])
            self.assertFalse(report["format_confirmed_by_user"])
            self.assertEqual(report["expected_bytes_per_second_under_assumption"], 32000)
            self.assertIsNotNone(report["observed_bytes_per_second"])
            self.assertFalse(output.exists())
            self.assertFalse(output.with_suffix(".wav.json").exists())

    async def test_odd_packet_fragments_reconstruct_pcm_exactly(self):
        pcm = struct.pack("<hhhh", 1, -1, 32767, -32768)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "record.wav"
            report = await self.session([(0, pcm[:1]), (0, pcm[1:3]), (0, pcm[3:5]), (0, pcm[5:])], output)
            with wave.open(str(output), "rb") as audio:
                self.assertEqual((audio.getnchannels(), audio.getsampwidth(), audio.getframerate()), (1, 2, 16000))
                self.assertEqual(audio.getnframes(), 4)
                self.assertEqual(audio.readframes(4), pcm)
            self.assertEqual(report["actual_audio_samples_written"], 4)
            self.assertEqual(report["discarded_final_fragment_bytes"], 0)
            metadata = json.loads(output.with_suffix(".wav.json").read_text())
            self.assertEqual(metadata["packet_stats"], report["packet_stats"])
            self.assertFalse(metadata["integrity"]["continuity_verified"])
            self.assertTrue(metadata["format_confirmed_by_user"])
            self.assertFalse(metadata["format_verified_by_tool"])

    async def test_incomplete_sample_is_reported_and_not_padded_as_silence(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "odd.wav"
            report = await self.session([(0, b"\x01\x00\xff")], output)
            self.assertEqual(report["actual_audio_samples_written"], 1)
            self.assertEqual(report["discarded_final_fragment_bytes"], 1)
            self.assertIn("incomplete_final_sample_byte_discarded", report["integrity"]["flags"])
            with wave.open(str(output), "rb") as audio:
                self.assertEqual(audio.readframes(5), b"\x01\x00")

    async def test_audio_sample_cap_stops_fast_stream_without_large_buffer(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "bounded.wav"
            report = await self.session([(0, b"\x01\x00" * 100)], output,
                                        seconds=0.05, sample_rate=1000, stall_seconds=0.1, gap_seconds=0.05)
            self.assertEqual(report["stop_reason"], "audio_sample_limit")
            self.assertEqual(report["actual_audio_samples_written"], 50)
            self.assertEqual(report["bytes_trimmed_at_sample_limit"], 100)
            with wave.open(str(output), "rb") as audio:
                self.assertEqual(audio.getnframes(), 50)

    async def test_stalled_stream_stops_and_preserves_partial_recording(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "stall.wav"
            report = await self.session([(0, b"\x01\x00")], output, seconds=0.3,
                                        stall_seconds=0.05, gap_seconds=0.02, linger=0.15)
            self.assertEqual(report["stop_reason"], "no_binary_audio_timeout")
            self.assertEqual(report["actual_audio_samples_written"], 1)
            self.assertIn("no_binary_audio_timeout", report["integrity"]["flags"])
            self.assertLess(report["receive_wall_seconds"], 0.15)
            self.assertTrue(output.with_suffix(".wav.json").is_file())

    async def test_text_packets_do_not_extend_binary_stall_deadline(self):
        with tempfile.TemporaryDirectory() as folder:
            report = await self.session([(0, "hello")], Path(folder) / "none.wav", False,
                                        seconds=0.3, stall_seconds=0.05, gap_seconds=0.02, linger=0.15)
            self.assertEqual(report["stop_reason"], "no_binary_audio_timeout")
            self.assertIn("no_binary_audio", report["integrity"]["flags"])
            self.assertEqual(report["actual_audio_samples_written"], 0)

    async def test_receive_gaps_are_recorded_without_inserting_samples(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "gap.wav"
            report = await self.session([(0, b"\x01\x00"), (0.03, b"\x02\x00")], output,
                                        gap_seconds=0.01)
            self.assertGreaterEqual(report["receive_gap_count"], 1)
            self.assertEqual(report["actual_audio_samples_written"], 2)
            self.assertIn("observed_receive_gaps", report["integrity"]["flags"])
            with wave.open(str(output), "rb") as audio:
                self.assertEqual(audio.readframes(5), b"\x01\x00\x02\x00")

    async def test_obvious_wav_container_is_not_saved_as_raw_pcm(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "container.wav"
            report = await self.session([(0, b"RIFF\x00\x00\x00\x00WAVEfmt ")], output)
            self.assertEqual(report["stop_reason"], "unexpected_wav_container_raw_pcm_required")
            self.assertFalse(output.exists())
            self.assertIn("wav_header_seen_in_expected_raw_stream", report["integrity"]["flags"])

    async def test_interruption_finalizes_wav_and_records_integrity(self):
        from websockets.asyncio.server import serve
        received = asyncio.Event()
        release = asyncio.Event()
        async def handler(socket):
            await socket.send(b"\x01\x00")
            received.set()
            await release.wait()
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "interrupted.wav"
            async with serve(handler, "127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                task = asyncio.create_task(collect(f"ws://127.0.0.1:{port}", 1, 16000, output, True))
                await received.wait()
                # Let the client receive and flush the first packet before cancellation.
                for _ in range(100):
                    if output.exists():
                        break
                    await asyncio.sleep(0.005)
                task.cancel()
                report = await task
                release.set()
            self.assertEqual(report["stop_reason"], "interrupted")
            self.assertEqual(report["actual_audio_samples_written"], 1)
            self.assertIn("interrupted", report["integrity"]["flags"])
            self.assertTrue(output.with_suffix(".wav.json").exists())


if __name__ == "__main__":
    unittest.main()
