"""Deterministic signal/decision tests; these do not measure model accuracy."""

import unittest

import numpy as np

from clinical_ears.core import DecisionConfig, PCMWindowBuffer, decide_scores, inspect_audio


class AudioInspectionTests(unittest.TestCase):
    sample_rate = 16000

    def test_empty_corrupt_and_out_of_range_audio_are_unavailable(self):
        for audio in (
            np.array([], dtype=np.float32),
            np.array([0.0, np.nan], dtype=np.float32),
            np.array([0.0, np.inf], dtype=np.float32),
            np.array([0.0, 1.2], dtype=np.float32),
            np.array([-1.2, 0.0], dtype=np.float32),
        ):
            with self.subTest(audio=audio):
                self.assertEqual(
                    inspect_audio(audio, self.sample_rate)["status"],
                    "stream_unavailable",
                )

    def test_silent_file_has_no_target(self):
        result = inspect_audio(np.zeros(self.sample_rate), self.sample_rate)
        self.assertEqual(result["status"], "no_target_detected")

    def test_stuck_live_input_is_unavailable_instead_of_a_negative_detection(self):
        for level in (0.0, 0.1, -0.1):
            with self.subTest(level=level):
                result = inspect_audio(
                    np.full(2 * self.sample_rate, level), self.sample_rate, live=True
                )
                self.assertEqual(result["status"], "stream_unavailable")

    def test_quiet_fluctuating_live_audio_has_no_target(self):
        t = np.arange(2 * self.sample_rate) / self.sample_rate
        result = inspect_audio(0.0001 * np.sin(2 * np.pi * 300 * t), self.sample_rate, live=True)
        self.assertEqual(result["status"], "no_target_detected")

    def test_short_event_in_a_long_silent_window_reaches_the_model(self):
        # Whole-window RMS is below -55 dBFS; the 20 ms event is above it.
        audio = np.zeros(10 * self.sample_rate)
        event_length = self.sample_rate // 50
        t = np.arange(event_length) / self.sample_rate
        audio[3 * self.sample_rate : 3 * self.sample_rate + event_length] = (
            0.005 * np.sin(2 * np.pi * 1000 * t)
        )
        self.assertIsNone(inspect_audio(audio, self.sample_rate))

    def test_custom_silence_threshold_changes_gate_without_rescaling_audio(self):
        t = np.arange(self.sample_rate) / self.sample_rate
        audio = 0.001 * np.sin(2 * np.pi * 500 * t)
        before = audio.copy()
        quiet = inspect_audio(audio, self.sample_rate, config=DecisionConfig(silence_dbfs=-55))
        active = inspect_audio(audio, self.sample_rate, config=DecisionConfig(silence_dbfs=-70))
        self.assertEqual(quiet["status"], "no_target_detected")
        self.assertIsNone(active)
        np.testing.assert_array_equal(audio, before)


class DecisionTests(unittest.TestCase):
    classes = ["Coughing_Audios", "Wheezing_Audios", "Groaning_Audios"]

    def test_high_score_with_clear_margin_is_detected_and_scores_are_unchanged(self):
        scores = np.array([0.8, 0.15, 0.05])
        before = scores.copy()
        result = decide_scores(scores, self.classes, DecisionConfig())
        self.assertEqual(result["status"], "target_detected")
        self.assertEqual(result["scores"], dict(zip(self.classes, scores)))
        np.testing.assert_array_equal(scores, before)

    def test_low_top_score_is_uncertain_not_no_target(self):
        result = decide_scores([0.4, 0.35, 0.25], self.classes, DecisionConfig())
        self.assertEqual(result["status"], "uncertain")

    def test_ambiguous_top_classes_are_rejected_even_above_score_threshold(self):
        result = decide_scores(
            [0.51, 0.49, 0.0],
            self.classes,
            DecisionConfig(min_score=0.5, min_margin=0.15),
        )
        self.assertEqual(result["status"], "uncertain")

    def test_clear_background_prediction_has_no_target(self):
        result = decide_scores(
            [0.1, 0.8, 0.1],
            ["Coughing_Audios", "background", "Wheezing_Audios"],
            DecisionConfig(),
        )
        self.assertEqual(result["status"], "no_target_detected")

    def test_uncertain_background_is_still_uncertain(self):
        result = decide_scores(
            [0.3, 0.4, 0.3],
            ["Coughing_Audios", "background", "Wheezing_Audios"],
            DecisionConfig(),
        )
        self.assertEqual(result["status"], "uncertain")

    def test_class_threshold_can_reject_an_otherwise_accepted_result(self):
        result = decide_scores(
            [0.8, 0.15, 0.05],
            self.classes,
            DecisionConfig(class_thresholds={"Coughing_Audios": 0.9}),
        )
        self.assertEqual(result["status"], "uncertain")

    def test_invalid_scores_raise_instead_of_producing_a_detection(self):
        for scores in (
            [],
            [0.8, 0.2],
            [np.nan, 0.5, 0.5],
            [np.inf, 0.0, 0.0],
            [-0.1, 0.6, 0.5],
            [1.1, 0.0, 0.0],
            [0.8, 0.7, 0.6],
        ):
            with self.subTest(scores=scores):
                with self.assertRaises(ValueError):
                    decide_scores(scores, self.classes, DecisionConfig())

    def test_duplicate_labels_cannot_silently_overwrite_scores(self):
        with self.assertRaises(ValueError):
            decide_scores([0.8, 0.1, 0.1], ["cough", "cough", "wheeze"], DecisionConfig())

    def test_invalid_thresholds_fail_before_any_predictions(self):
        for settings in (
            {"min_score": -0.1},
            {"min_margin": 1.1},
            {"silence_dbfs": float("nan")},
            {"class_thresholds": {"cough": float("inf")}},
        ):
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    DecisionConfig(**settings)


class PCMBufferTests(unittest.TestCase):
    def make_buffer(self):
        return PCMWindowBuffer(sample_rate=10, window_seconds=0.4, hop_seconds=0.2, max_seconds=1)

    def assert_window(self, window, start, samples):
        self.assertEqual(window[0], start)
        np.testing.assert_allclose(window[1], np.asarray(samples, dtype=np.float32) / 32768.0)

    def test_overlap_and_overflow_are_retained_across_messages(self):
        buffer = self.make_buffer()
        samples = np.arange(8, dtype="<i2")
        self.assertEqual(buffer.push(samples[:3].tobytes()), [])
        windows = buffer.push(samples[3:6].tobytes())
        self.assertEqual(len(windows), 2)
        self.assert_window(windows[0], 0, samples[0:4])
        self.assert_window(windows[1], 2, samples[2:6])
        windows = buffer.push(samples[6:8].tobytes())
        self.assertEqual(len(windows), 1)
        self.assert_window(windows[0], 4, samples[4:8])

    def test_odd_byte_messages_do_not_shift_sample_boundaries(self):
        buffer = self.make_buffer()
        samples = np.array([-32768, -1, 0, 32767], dtype="<i2")
        payload = samples.tobytes()
        self.assertEqual(buffer.push(payload[:1]), [])
        self.assertEqual(buffer.push(payload[1:5]), [])
        windows = buffer.push(payload[5:])
        self.assertEqual(len(windows), 1)
        self.assert_window(windows[0], 0, samples)

    def test_packetization_does_not_change_windows_or_timestamps(self):
        samples = np.arange(9, dtype="<i2")
        payload = samples.tobytes()
        all_at_once = self.make_buffer().push(payload)
        fragmented = self.make_buffer()
        one_byte_at_a_time = []
        for byte in payload:
            one_byte_at_a_time.extend(fragmented.push(bytes([byte])))
        self.assertEqual(len(all_at_once), len(one_byte_at_a_time))
        for expected, actual in zip(all_at_once, one_byte_at_a_time):
            self.assertEqual(actual[0], expected[0])
            np.testing.assert_array_equal(actual[1], expected[1])

    def test_reset_clears_overlap_and_half_a_sample_and_restarts_timestamps(self):
        buffer = self.make_buffer()
        buffer.push(np.arange(5, dtype="<i2").tobytes() + b"\xff")
        buffer.reset()
        new_samples = np.array([100, 101, 102, 103], dtype="<i2")
        windows = buffer.push(new_samples.tobytes())
        self.assertEqual(len(windows), 1)
        self.assert_window(windows[0], 0, new_samples)

    def test_empty_message_does_not_create_audio(self):
        self.assertEqual(self.make_buffer().push(b""), [])

    def test_oversized_packet_is_explicitly_rejected_without_silent_data_loss(self):
        buffer = self.make_buffer()
        with self.assertRaises(BufferError):
            buffer.push(np.arange(11, dtype="<i2").tobytes())
        buffer.reset()
        samples = np.array([10, 11, 12, 13], dtype="<i2")
        windows = buffer.push(samples.tobytes())
        self.assertEqual(len(windows), 1)
        self.assert_window(windows[0], 0, samples)

    def test_invalid_window_configuration_fails_early(self):
        for overrides in (
            {"sample_rate": 0},
            {"sample_rate": -1},
            {"window_seconds": 0},
            {"hop_seconds": 0},
            {"hop_seconds": -1},
            {"max_seconds": 0.3},
        ):
            settings = dict(sample_rate=10, window_seconds=0.4, hop_seconds=0.2, max_seconds=1)
            settings.update(overrides)
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    PCMWindowBuffer(**settings)


if __name__ == "__main__":
    unittest.main()
