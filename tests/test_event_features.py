"""Signal/feature contract tests; these do not measure detection accuracy."""

import unittest

import numpy as np

from clinical_ears.event_features import pool_event_embeddings, prepare_event_audio


class EventAudioTests(unittest.TestCase):
    def test_short_audio_keeps_duration_and_gain_without_padding(self):
        samples = np.array([0.0, 0.025, -0.05, 0.01], dtype=np.float64)
        original = samples.copy()
        prepared = prepare_event_audio(samples, 16000)
        self.assertEqual(prepared.dtype, np.float32)
        self.assertEqual(len(prepared), len(samples))
        np.testing.assert_array_equal(prepared, original.astype(np.float32))
        np.testing.assert_array_equal(samples, original)
        prepared[0] = 0.5
        self.assertEqual(samples[0], 0)

    def test_stereo_is_averaged_without_channel_normalization(self):
        samples = np.array([[0.3, 0.1], [-0.3, 0.1], [0.02, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(
            prepare_event_audio(samples, 16000), [0.2, -0.1, 0.01], atol=1e-7
        )
        np.testing.assert_array_equal(
            prepare_event_audio(samples[:, :1], 16000), samples[:, 0]
        )

    def test_resample_preserves_duration_and_tone_gain(self):
        source_sr = 48000
        samples = 0.04 * np.sin(2 * np.pi * 440 * np.arange(source_sr) / source_sr)
        prepared = prepare_event_audio(samples, source_sr)
        expected = 0.04 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)
        self.assertEqual(len(prepared), 16000)
        np.testing.assert_allclose(prepared[100:-100], expected[100:-100], atol=0.0001)

    def test_cap_precedes_resampling_so_later_events_cannot_leak_in(self):
        source_sr = 8000
        samples = np.zeros(11 * source_sr, dtype=np.float32)
        samples[10 * source_sr:] = 0.8
        prepared = prepare_event_audio(samples, source_sr)
        self.assertEqual(len(prepared), 10 * 16000)
        np.testing.assert_array_equal(prepared, np.zeros(10 * 16000, dtype=np.float32))

    def test_silence_stays_silence_and_empty_audio_is_invalid(self):
        prepared = prepare_event_audio(np.zeros(100, dtype=np.float32), 16000)
        np.testing.assert_array_equal(prepared, np.zeros(100, dtype=np.float32))
        with self.assertRaises(ValueError):
            prepare_event_audio(np.array([], dtype=np.float32), 16000)

    def test_invalid_samples_and_shapes_raise(self):
        for samples in (
            np.array([0, 1], dtype=np.int16),
            np.array([0.0, np.nan]),
            np.array([np.inf, 0.0]),
            np.array([0.0, -1.01]),
            np.array([[1.1, -1.1]]),  # Averaging must not hide invalid channels.
            np.zeros((10, 0)), np.zeros((10, 3)), np.zeros((1, 2, 3)), np.array(0.0),
        ):
            with self.subTest(shape=samples.shape, dtype=samples.dtype):
                with self.assertRaises(ValueError):
                    prepare_event_audio(samples, 16000)

    def test_corrupt_samples_beyond_cap_are_rejected(self):
        samples = np.zeros(11 * 16000, dtype=np.float32)
        samples[-1] = np.nan
        with self.assertRaises(ValueError):
            prepare_event_audio(samples, 16000)

    def test_invalid_rates_raise(self):
        for rate in (0, -16000, 16000.0, True, np.bool_(True), "16000", None):
            with self.subTest(rate=rate):
                with self.assertRaises(ValueError):
                    prepare_event_audio(np.zeros(10, dtype=np.float32), rate)


class EventPoolingTests(unittest.TestCase):
    def test_mean_then_max_keeps_short_events_among_quiet_frames(self):
        frames = np.zeros((20, 1024), dtype=np.float32)
        frames[7, 0] = 8.0
        frames[:, 1] = np.arange(20)
        frames[:, 2] = -np.arange(20) - 1
        original = frames.copy()
        pooled = pool_event_embeddings(frames)
        self.assertEqual(pooled.shape, (2048,))
        self.assertEqual(pooled.dtype, np.float32)
        np.testing.assert_allclose(pooled[:1024], frames.mean(axis=0))
        np.testing.assert_array_equal(pooled[1024:], frames.max(axis=0))
        self.assertAlmostEqual(float(pooled[0]), 0.4)
        self.assertEqual(pooled[1024], 8)
        self.assertEqual(pooled[1026], -1)
        np.testing.assert_array_equal(frames, original)

    def test_single_frame_is_kept_in_both_halves(self):
        frame = np.linspace(-1, 1, 1024, dtype=np.float32)
        np.testing.assert_array_equal(
            pool_event_embeddings(frame[None, :]), np.concatenate((frame, frame))
        )

    def test_empty_wrong_width_nonfinite_and_nonfloat_frames_raise(self):
        for frames in (
            np.zeros((0, 1024), dtype=np.float32),
            np.zeros((2, 512), dtype=np.float32),
            np.zeros((1024,), dtype=np.float32),
            np.zeros((1, 1024, 1), dtype=np.float32),
            np.full((1, 1024), np.nan), np.full((1, 1024), np.inf),
            np.zeros((1, 1024), dtype=np.int32),
            np.full((1, 1024), np.finfo(np.float64).max),
        ):
            with self.subTest(shape=frames.shape, dtype=frames.dtype):
                with self.assertRaises(ValueError):
                    pool_event_embeddings(frames)


if __name__ == "__main__":
    unittest.main()
