"""Auscultation inference keeps input state, findings, and machine output honest."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from clinical_ears.__main__ import main
from clinical_ears.artifacts import sha256_file
from clinical_ears.core import DecisionConfig
from clinical_ears import respiratory_features as features
from clinical_ears.respiratory import (
    RespiratoryBackend, analyze_respiratory, format_respiratory_summary,
    _validate_policy,
)


def policy():
    return dict(schema_version=1, fit_split='policy_val', probability_calibrated=False,
                test_used_for_selection=False, silence_dbfs=-100.0,
                thresholds={key: {'positive': .5, 'negative': -.5} for key in features.TARGETS})


def bundle(path):
    np.savez(path / 'artifact.npz', placeholder=np.zeros(1))
    (path / 'decision_policy.json').write_text(json.dumps(policy()))
    metadata = dict(schema_version=1, status='complete', recording_domain='auscultation',
                    test_used_for_selection=False,
                    feature_pipeline=features.FEATURE_PIPELINE, feature_dim=features.FEATURE_DIM,
                    sample_rate=features.SAMPLE_RATE, min_seconds=features.MIN_SECONDS,
                    max_seconds=features.MAX_SECONDS, silence_dbfs=features.SILENCE_DBFS,
                    targets=list(features.TARGETS),
                    classes=['normal', 'crackle', 'wheeze', 'both'], artifact_file='artifact.npz',
                    artifact_sha256={'artifact.npz': sha256_file(path / 'artifact.npz')},
                    decision_policy_sha256=sha256_file(path / 'decision_policy.json'))
    (path / 'metadata.json').write_text(json.dumps(metadata))
    return metadata


def findings(states=('absent', 'absent')):
    accepted = [label for label, state in zip(features.TARGETS, states) if state == 'present']
    status = ('target_detected' if accepted else 'uncertain' if 'uncertain' in states
              else 'no_wheeze_crackle_detected')
    return dict(status=status, reason='fixture', label=('both' if len(accepted) == 2 else
                 accepted[0] if accepted else 'normal' if status == 'no_wheeze_crackle_detected' else None),
                accepted_findings=accepted,
                findings={target: {'state': state, 'signed_margin': 12.3456}
                          for target, state in zip(features.TARGETS, states)},
                probability_calibrated=False)


def fake_backend():
    return SimpleNamespace(config=DecisionConfig(silence_dbfs=-100), policy=policy(), research_status=None,
                           features=SimpleNamespace(MIN_SECONDS=.25, MAX_SECONDS=60),
                           targets=features.TARGETS, model_dir=Path('/tmp/respiratory-v1'),
                           predict=Mock(return_value=findings()))


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.metadata = bundle(self.path)

    def write_metadata(self):
        (self.path / 'metadata.json').write_text(json.dumps(self.metadata))

    def test_metadata_and_policy_are_checked_without_loading_numeric_model(self):
        with patch.object(features, 'load_svm') as load:
            backend = RespiratoryBackend(self.path)
        self.assertEqual(backend.targets, ('crackle', 'wheeze'))
        self.assertIsNone(backend.artifact)
        load.assert_not_called()

    def test_artifact_and_policy_checksum_tampering_is_rejected(self):
        for name in ('artifact.npz', 'decision_policy.json'):
            with self.subTest(name=name):
                original = (self.path / name).read_bytes()
                (self.path / name).write_bytes(original + b' ')
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    RespiratoryBackend(self.path)
                (self.path / name).write_bytes(original)

    def test_wrong_class_domain_feature_schema_and_external_paths_are_rejected(self):
        for key, value in [('classes', ['normal', 'wheeze', 'crackle', 'both']),
                           ('recording_domain', 'ambient'), ('feature_dim', 1),
                           ('schema_version', 9), ('test_used_for_selection', True), ('artifact_file', '../artifact.npz')]:
            with self.subTest(key=key):
                previous = self.metadata[key]
                self.metadata[key] = value
                self.write_metadata()
                with self.assertRaises(ValueError):
                    RespiratoryBackend(self.path)
                self.metadata[key] = previous
                self.write_metadata()

    def test_locked_policy_rejects_test_selection_silence_drift_and_bad_cutoffs(self):
        mutations = [lambda p: p.update(test_used_for_selection=True),
                     lambda p: p.update(silence_dbfs=-55),
                     lambda p: p.update(fit_split='test'),
                     lambda p: p['thresholds']['wheeze'].update(positive=float('nan')),
                     lambda p: p['thresholds']['wheeze'].update(positive=True),
                     lambda p: p['thresholds']['wheeze'].update(negative=.5)]
        for mutate in mutations:
            value = policy()
            mutate(value)
            with self.subTest(policy=value), self.assertRaises(ValueError):
                _validate_policy(value, features.TARGETS)
        disabled = policy()
        disabled['thresholds']['wheeze'] = {'positive': None, 'negative': None}
        _validate_policy(disabled, features.TARGETS)

    def test_binary_findings_preserve_partial_evidence_and_raw_margins(self):
        for margins, status, accepted, label in [
            ([1, -1], 'target_detected', ['crackle'], 'crackle'),
            ([-1, 1], 'target_detected', ['wheeze'], 'wheeze'),
            ([1, 1], 'target_detected', ['crackle', 'wheeze'], 'both'),
            ([-1, -1], 'no_wheeze_crackle_detected', [], 'normal'),
            ([0, -1], 'uncertain', [], None),
            ([1, 0], 'target_detected', ['crackle'], 'crackle')]:
            backend = RespiratoryBackend(self.path)
            with self.subTest(margins=margins), patch.object(backend, 'load_artifact', return_value={}), \
                 patch.object(backend, 'extract_features', return_value=np.zeros(features.FEATURE_DIM)), \
                 patch.object(backend, 'model_margins', return_value=np.asarray([margins])):
                result = backend.predict(np.ones(1000), 4000)
            self.assertEqual(result['status'], status)
            self.assertEqual(result['accepted_findings'], accepted)
            self.assertEqual(result['label'], label)
            self.assertFalse(result['probability_calibrated'])
            self.assertEqual(result['findings']['crackle']['signed_margin'], margins[0])
            if margins == [1, 0]:
                self.assertEqual(result['findings']['wheeze']['state'], 'uncertain')
                self.assertEqual(result['reason'], 'positive_finding_other_uncertain')

    def test_optional_post_test_assessment_is_bound_to_frozen_artifact_and_policy(self):
        self.assertIsNone(RespiratoryBackend(self.path).research_status)
        card = dict(schema_version=1, readiness='insufficient_held_out_performance',
                    artifact_sha256=self.metadata['artifact_sha256']['artifact.npz'],
                    decision_policy_sha256=self.metadata['decision_policy_sha256'],
                    message='This model performed poorly on unseen patients; research inspection only.',
                    evidence='reports/respiratory-v1/evaluation.json')
        path = self.path / 'research_status.json'
        path.write_text(json.dumps(card))
        self.assertEqual(RespiratoryBackend(self.path).research_status, card)
        for key, value in [('artifact_sha256', 'wrong'), ('decision_policy_sha256', 'wrong'),
                           ('readiness', 'validated'), ('schema_version', True)]:
            wrong = dict(card, **{key: value})
            path.write_text(json.dumps(wrong))
            with self.subTest(key=key), self.assertRaises(ValueError):
                RespiratoryBackend(self.path)

    def test_model_cannot_change_between_verification_and_lazy_load(self):
        backend = RespiratoryBackend(self.path)
        with (self.path / 'artifact.npz').open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            backend.predict(np.zeros(1000), 4000)


class FileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'example.wav'
        self.backend = fake_backend()
        self.args = SimpleNamespace(audio=self.path, recording_type='auscultation', model_dir=None,
                                    start=None, end=None, activity_monitor=False)

    def write_audio(self, seconds=11.2, rate=8000, amplitude=.05, channels=None):
        audio = amplitude * np.sin(2 * np.pi * 300 * np.arange(round(seconds * rate)) / rate)
        if channels == 'antiphase':
            audio = np.stack((audio, -audio), axis=1)
        sf.write(self.path, audio, rate, subtype='FLOAT')
        return audio

    def analyze(self, guard=None):
        with patch('clinical_ears.respiratory.RespiratoryBackend', return_value=self.backend), \
             patch('clinical_ears.respiratory.guard', guard or Mock()):
            return analyze_respiratory(self.args)

    def test_whole_file_uses_adjacent_bounded_windows_and_original_time(self):
        self.write_audio()
        guard = Mock()
        record = self.analyze(guard)
        self.assertEqual([(w['start_seconds'], w['end_seconds']) for w in record['windows']],
                         [(0, 5), (5, 10), (10, 11.2)])
        self.assertEqual(self.backend.predict.call_count, 3)
        self.assertEqual(guard.call_count, 4)
        self.assertLessEqual(max(len(call.args[0]) for call in self.backend.predict.call_args_list), 40000)
        self.assertEqual(record['temporal']['mode'], 'fixed_windows')
        self.assertFalse(record['temporal']['event_timing_validated'])
        self.assertAlmostEqual(sum(record['summary']['duration_seconds_by_status'].values()), 11.2)
        self.assertIn('not expert-annotated', ' '.join(record['warnings']))

    def test_explicit_segment_is_not_claimed_as_an_annotated_cycle(self):
        self.write_audio()
        self.args.start, self.args.end = 1.25, 3.5
        record = self.analyze()
        self.assertEqual(len(record['windows']), 1)
        self.assertEqual(record['start_seconds'], 1.25)
        self.assertEqual(record['end_seconds'], 3.5)
        self.assertEqual(record['duration_seconds'], 2.25)
        self.assertEqual(record['temporal']['mode'], 'explicit_segment')
        self.assertNotIn('expert', record['temporal']['count_unit'])
        self.assertEqual(len(self.backend.predict.call_args.args[0]), 18000)

    def test_digital_quiet_invalid_and_stereo_cancellation_do_not_load_model(self):
        for mode, status in [('quiet', 'quiet'), ('invalid', 'invalid_audio'), ('antiphase', 'uncertain')]:
            with self.subTest(mode=mode):
                self.backend.predict.reset_mock()
                if mode == 'invalid':
                    sf.write(self.path, np.ones(8000), 8000, subtype='FLOAT')
                else:
                    self.write_audio(seconds=1, amplitude=0 if mode == 'quiet' else .05,
                                     channels='antiphase' if mode == 'antiphase' else None)
                record = self.analyze()
                self.assertEqual(record['status'], status)
                self.assertEqual(record['accepted_findings'], [])
                self.backend.predict.assert_not_called()

    def test_absent_band_energy_is_invalid_and_does_not_abort_a_long_file(self):
        self.write_audio(seconds=10)
        self.backend.predict.side_effect = [features.NoUsableRespiratorySignal('No usable energy in respiratory frequency band'), findings()]
        record = self.analyze()
        self.assertEqual(record['windows'][0]['status'], 'invalid_audio')
        self.assertEqual(record['windows'][1]['status'], 'no_wheeze_crackle_detected')
        self.assertEqual(record['quality'], 'partial_invalid')
        self.assertEqual(record['summary']['duration_seconds_by_status']['invalid_audio'], 5)

    def test_low_level_chest_audio_is_not_gated_by_ambient_silence_cutoff(self):
        self.write_audio(seconds=1, amplitude=.0003)
        self.analyze()
        self.backend.predict.assert_called_once()

    def test_active_short_tail_is_uncertain_not_normal(self):
        self.write_audio(seconds=5.1)
        record = self.analyze()
        self.assertEqual(record['windows'][-1]['status'], 'uncertain')
        self.assertEqual(record['windows'][-1]['reason'], 'audio_too_short_for_model')
        self.assertAlmostEqual(record['summary']['duration_seconds_by_status']['uncertain'], .1)

    def test_memory_warning_stops_before_next_window(self):
        self.write_audio()
        guard = Mock(side_effect=[None, None, RuntimeError('Memory pressure is warning')])
        with self.assertRaisesRegex(RuntimeError, 'warning'):
            self.analyze(guard)
        self.assertEqual(self.backend.predict.call_count, 1)

    def test_invalid_crops_and_ambient_domain_are_rejected(self):
        self.write_audio()
        for start, end in [(float('nan'), None), (0, float('inf')), (-1, 2), (5, 4), (0, 12), (1, 1.000000001)]:
            with self.subTest(start=start, end=end):
                self.args.start, self.args.end = start, end
                with self.assertRaises(ValueError):
                    self.analyze()
        self.args.start, self.args.end, self.args.recording_type = None, None, 'ambient'
        with self.assertRaisesRegex(ValueError, 'auscultation'):
            self.analyze()

    def test_partial_findings_remain_uncertain_in_summary_and_no_margin_percent_is_printed(self):
        self.write_audio(seconds=2)
        self.backend.predict.return_value = findings(('present', 'uncertain'))
        record = self.analyze()
        original = copy.deepcopy(record)
        summary = format_respiratory_summary(record)
        self.assertIn('Crackles: detected; Wheezing: uncertain', summary)
        self.assertNotIn('12.3456', summary)
        self.assertNotIn('%', summary)
        self.assertIn('unresolved second finding', summary)
        self.assertIn('not counts of breaths', summary)
        self.assertIn('not mean healthy', summary)
        self.assertEqual(record, original)

    def test_failed_held_out_assessment_is_prominent_and_does_not_change_predictions(self):
        self.write_audio(seconds=2)
        self.backend.predict.return_value = findings(('uncertain', 'present'))
        message = 'This model performed poorly on unseen patients; use it only to inspect this research experiment, not for monitoring or alarms.'
        self.backend.research_status = dict(schema_version=1,
            readiness='insufficient_held_out_performance', message=message,
            artifact_sha256='fixture', decision_policy_sha256='fixture',
            evidence='reports/respiratory-v1/evaluation.json')
        record = self.analyze()
        self.assertEqual(record['research_status'], self.backend.research_status)
        self.assertIn(message, record['warnings'])
        self.assertEqual(record['accepted_findings'], ['wheeze'])
        text = format_respiratory_summary(record)
        self.assertLess(text.index(message), text.index('Result:'))
        self.assertEqual(text.count(message), 1)

    def test_disabled_positive_cutoff_is_prominent_without_changing_findings(self):
        self.write_audio(seconds=2)
        self.backend.policy['thresholds']['crackle']['positive'] = None
        self.backend.predict.return_value = findings(('uncertain', 'present'))
        record = self.analyze()
        self.assertEqual(record['positive_detection_enabled'], {'crackle': False, 'wheeze': True})
        self.assertEqual(record['accepted_findings'], ['wheeze'])
        self.assertEqual(record['windows'][0]['findings']['crackle']['state'], 'uncertain')
        note = "Crackle positive detection is disabled by this model's validation policy."
        self.assertIn(note, record['warnings'])
        summary = format_respiratory_summary(record)
        self.assertIn(note, summary)
        self.assertLess(summary.index(note), summary.index('Result:'))
        self.assertIn('Crackles: uncertain (positive detection disabled)', summary)
        self.assertNotIn('Crackles: detected', summary)
        self.backend.predict.return_value = findings(('absent', 'present'))
        negative = self.analyze()
        self.assertEqual(negative['windows'][0]['findings']['crackle']['state'], 'absent')
        self.assertIn('Crackles: not detected (positive detection disabled)', format_respiratory_summary(negative))

    def test_separate_wheeze_crackle_windows_do_not_imply_simultaneous_both(self):
        self.write_audio(seconds=10)
        self.backend.predict.side_effect = [findings(('present', 'absent')), findings(('absent', 'present'))]
        record = self.analyze()
        summary = format_respiratory_summary(record)
        self.assertIn('(in separate analysis regions)', summary)
        self.assertEqual(record['accepted_findings'], ['crackle', 'wheeze'])


class Terminal(io.StringIO):
    def __init__(self, tty=False):
        super().__init__()
        self.tty = tty
    def isatty(self):
        return self.tty


class CliTests(unittest.TestCase):
    def test_cli_preserves_json_for_captured_output_and_output_files(self):
        record = {'status': 'fixture'}
        for tty, flags, show_summary in [(False, [], False), (True, [], True),
                                         (False, ['--summary'], True), (True, ['--json-only'], False)]:
            with self.subTest(tty=tty, flags=flags), tempfile.TemporaryDirectory() as directory:
                output = Terminal(tty)
                filename = Path(directory) / 'result.jsonl'
                with patch('clinical_ears.__main__.final_selection', return_value=False), patch('sys.stdout', output), \
                     patch('clinical_ears.respiratory.analyze_respiratory', return_value=record), \
                     patch('clinical_ears.respiratory.format_respiratory_summary', return_value='READABLE SUMMARY'):
                    code = main(['respiratory', 'unused.wav', '--recording-type', 'auscultation',
                                 '--output', str(filename), *flags])
                self.assertEqual(code, 0)
                lines = output.getvalue().splitlines()
                self.assertEqual(json.loads(lines[0])['status'], 'fixture')
                self.assertEqual('READABLE SUMMARY' in output.getvalue(), show_summary)
                self.assertEqual(len(filename.read_text().splitlines()), 1)
                self.assertEqual(json.loads(filename.read_text())['status'], 'fixture')

    def test_cli_requires_explicit_auscultation_domain(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(['respiratory', 'unused.wav'])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(['respiratory', 'unused.wav', '--recording-type', 'ambient'])


class FusionFeatureTests(unittest.TestCase):
    def test_all_chunks_contribute_to_global_frame_pooling_without_truncation(self):
        from clinical_ears import respiratory_fusion_features as fusion
        extractor = fusion.FrozenFeatureExtractor('/unused/yamnet')
        lengths = []
        def encoder(waveform):
            lengths.append(len(waveform))
            ordinal = len(lengths)
            count = {1: 2, 2: 3, 3: 1}[ordinal]
            frames = np.full((count, 1024), ordinal, np.float32)
            return None, SimpleNamespace(numpy=lambda: frames), None
        extractor.encoder = encoder
        extractor.tf = SimpleNamespace(float32=np.float32, convert_to_tensor=lambda array, dtype: array)
        waveform = (.01 * np.sin(np.arange(21 * 4000) * .2)).astype(np.float32)
        with patch.object(fusion, 'guard') as guarded:
            result = extractor.embedding_features(waveform, 4000)
        self.assertEqual(lengths, [160000, 160000, 16000])
        self.assertEqual(guarded.call_count, 3)
        self.assertEqual(result.shape, (2048,))
        np.testing.assert_allclose(result[:1024], 11 / 6)
        np.testing.assert_array_equal(result[1024:], 3)

    def test_full_fusion_gates_original_quiet_and_invalid_channels_before_backbone(self):
        from clinical_ears import respiratory_fusion_features as fusion
        extractor = fusion.FrozenFeatureExtractor('/unused/yamnet')
        active = (.05 * np.sin(np.arange(4000) * .2)).astype(np.float32)
        for waveform in [np.zeros(4000, np.float32), np.ones(4000, np.float32),
                         np.stack((active, -active), axis=1)]:
            with self.subTest(shape=waveform.shape), patch.object(extractor, '_load') as load:
                with self.assertRaises(ValueError):
                    extractor.extract_features(waveform, 4000)
                load.assert_not_called()

    def test_backbone_checksum_is_verified_before_any_tensorflow_load(self):
        from clinical_ears import respiratory_fusion_features as fusion
        extractor = fusion.FrozenFeatureExtractor('/unused/yamnet')
        with patch.object(fusion, 'guard'), patch.object(fusion, 'sha256_directory', return_value='wrong'), \
             patch('clinical_ears.backends.tensorflow') as tensorflow:
            with self.assertRaisesRegex(ValueError, 'checksum'):
                extractor._load()
            tensorflow.assert_not_called()

    def test_fusion_order_preserves_spectral_then_mean_max_contract(self):
        from clinical_ears import respiratory_fusion_features as fusion
        extractor = fusion.FrozenFeatureExtractor('/unused/yamnet')
        with patch.object(features, 'extract_features', return_value=np.arange(444, dtype=np.float32)), \
             patch.object(extractor, 'embedding_features', return_value=np.full(2048, 999, np.float32)):
            value = extractor.extract_features(np.ones(1000), 4000)
        np.testing.assert_array_equal(value[:444], np.arange(444))
        np.testing.assert_array_equal(value[444:], 999)
        self.assertEqual(value.dtype, np.float32)

    def test_linear_numeric_roundtrip_matches_independent_float64_formula(self):
        from clinical_ears import respiratory_fusion_features as fusion
        rng = np.random.default_rng(721)
        arrays = dict(schema_version=np.array([1]), mean=rng.normal(size=fusion.FEATURE_DIM),
                      scale=rng.uniform(.1, 3, fusion.FEATURE_DIM),
                      coef=rng.normal(size=(2, fusion.FEATURE_DIM)), intercept=np.array([.5, -.3]))
        values = rng.normal(size=(3, fusion.FEATURE_DIM)).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'artifact.npz'
            np.savez_compressed(path, **arrays)
            loaded = fusion.load_linear(path)
        actual = fusion.linear_margins(values, loaded)
        expected = np.array([[np.sum((row.astype(np.float64)-arrays['mean']) / arrays['scale'] * coef)
                              + intercept for coef, intercept in zip(arrays['coef'], arrays['intercept'])]
                             for row in values])
        self.assertEqual(actual.dtype, np.float64)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_linear_artifact_rejects_wrong_keys_shape_values_and_object_deserialization(self):
        from clinical_ears import respiratory_fusion_features as fusion
        arrays = dict(schema_version=np.array([1]), mean=np.zeros(fusion.FEATURE_DIM),
                      scale=np.ones(fusion.FEATURE_DIM), coef=np.zeros((2, fusion.FEATURE_DIM)),
                      intercept=np.zeros(2))
        mutations = [lambda a: a.update(extra=np.zeros(1)),
                     lambda a: a.update(coef=np.zeros((1, fusion.FEATURE_DIM))),
                     lambda a: a.update(scale=np.zeros(fusion.FEATURE_DIM)),
                     lambda a: a.update(intercept=np.array([float('nan'), 0])),
                     lambda a: a.update(intercept=np.array([{}, {}], dtype=object)),
                     lambda a: a.update(schema_version=np.array([True]))]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'artifact.npz'
            for mutate in mutations:
                value = copy.deepcopy(arrays)
                mutate(value)
                np.savez_compressed(path, **value)
                with self.subTest(keys=value.keys()), self.assertRaises(ValueError):
                    fusion.load_linear(path)

    def test_runtime_whitelists_fusion_and_uses_real_portable_linear_head(self):
        from clinical_ears import respiratory_fusion_features as fusion
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            metadata = bundle(path)
            np.savez_compressed(path / 'artifact.npz', schema_version=np.array([1]),
                                mean=np.zeros(fusion.FEATURE_DIM), scale=np.ones(fusion.FEATURE_DIM),
                                coef=np.zeros((2, fusion.FEATURE_DIM)), intercept=np.array([2., 0.]))
            metadata.update(feature_pipeline=fusion.FEATURE_PIPELINE, feature_dim=fusion.FEATURE_DIM,
                            sample_rate=fusion.SAMPLE_RATE, classifier=fusion.CLASSIFIER,
                            preprocessing=fusion.PREPROCESSING, backbone_sha256=fusion.BACKBONE_SHA256,
                            artifact_sha256={'artifact.npz': sha256_file(path / 'artifact.npz')})
            (path / 'metadata.json').write_text(json.dumps(metadata))
            backend = RespiratoryBackend(path)
            with patch.object(backend, 'extract_features', return_value=np.zeros(fusion.FEATURE_DIM)):
                record = backend.predict(np.zeros(4000), 4000)
            self.assertEqual(record['accepted_findings'], ['crackle'])
            self.assertEqual(record['findings']['wheeze']['state'], 'uncertain')
            for key, value in [('classifier', 'arbitrary'), ('backbone_sha256', 'wrong'),
                               ('preprocessing', 'crop-first-ten-seconds')]:
                original = metadata[key]
                metadata[key] = value
                (path / 'metadata.json').write_text(json.dumps(metadata))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    RespiratoryBackend(path)
                metadata[key] = original
