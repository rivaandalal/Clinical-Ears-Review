"""Preserve specialist decisions while presenting a combined result honestly."""

import copy
import io
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from clinical_ears.combined import (
    CombinedBackend,
    DEFAULT_BUNDLE,
    ROOT,
    analyze_combined,
    apply_expert_scores,
    read_bundle,
    combine_decisions,
    format_combined_summary,
)
from clinical_ears.core import DecisionConfig, decide_scores, result


COUGH = 'Coughing_Audios'
CRY = 'Crying_Audios'
HEAVY = 'Panting_Audios'
ROUTES = {COUGH: 'stable', CRY: 'vocal', HEAVY: 'heavy'}


def accepted(label, score=.9, margin=.8):
    return dict(status='target_detected', reason='score_and_margin_passed',
                label=label, candidate=label, score=score, margin=margin,
                scores={label: score, 'background': 1-score},
                probability_calibrated=False)


def background():
    return dict(status='no_target_detected', reason='trained_background_class',
                label=None, candidate='background', score=.9, margin=.8,
                scores={'background': .9, 'other': .1},
                probability_calibrated=False)


class CombinedDecisionTests(unittest.TestCase):
    def test_accepted_specialist_is_retained_with_provenance(self):
        decisions = {'stable': accepted(COUGH), 'vocal': background(),
                     'heavy': result('uncertain', 'low_score_or_ambiguous')}
        before = copy.deepcopy(decisions)
        combined = combine_decisions(decisions, ROUTES)
        self.assertEqual(combined['status'], 'target_detected')
        self.assertEqual(combined['label'], COUGH)
        self.assertFalse(combined['multiple_candidates'])
        self.assertEqual(combined['detections'][0]['model_id'], 'stable')
        self.assertEqual(combined['detections'][0]['score'], .9)
        self.assertEqual(combined['detections'][0]['margin'], .8)
        self.assertEqual(combined['experts'], before)
        self.assertEqual(decisions, before)

    def test_conflicting_experts_are_preserved_without_a_score_winner(self):
        decisions = {'stable': accepted(COUGH, .76, .51),
                     'vocal': accepted(CRY, .999, .998), 'heavy': background()}
        combined = combine_decisions(decisions, ROUTES)
        self.assertEqual(combined['status'], 'target_detected')
        self.assertIsNone(combined['label'])
        self.assertTrue(combined['multiple_candidates'])
        self.assertEqual({d['label'] for d in combined['detections']}, {COUGH, CRY})
        self.assertEqual({d['model_id'] for d in combined['detections']}, {'stable', 'vocal'})

    def test_an_unassigned_expert_cannot_replace_the_assigned_expert(self):
        decisions = {'stable': background(), 'vocal': accepted(COUGH), 'heavy': background()}
        combined = combine_decisions(decisions, ROUTES)
        self.assertEqual(combined['status'], 'uncertain')
        self.assertEqual(combined['detections'], [])
        self.assertIsNone(combined['label'])

    def test_background_requires_every_expert_to_accept_background(self):
        decisions = {name: background() for name in ('stable', 'vocal', 'heavy')}
        combined = combine_decisions(decisions, ROUTES)
        self.assertEqual(combined['status'], 'no_target_detected')
        self.assertEqual(combined['detections'], [])
        self.assertNotEqual(combined['reason'], 'silence')

    def test_background_from_one_head_does_not_hide_another_heads_uncertainty(self):
        decisions = {'stable': background(), 'vocal': background(),
                     'heavy': result('uncertain', 'audio_too_short_for_model')}
        combined = combine_decisions(decisions, ROUTES)
        self.assertEqual(combined['status'], 'uncertain')
        self.assertEqual(combined['detections'], [])

    def test_quiet_is_a_distinct_original_signal_state(self):
        decisions = {name: result('no_target_detected', 'silence')
                     for name in ('stable', 'vocal', 'heavy')}
        combined = combine_decisions(decisions, ROUTES)
        self.assertEqual(combined['status'], 'no_target_detected')
        self.assertEqual(combined['reason'], 'silence')
        self.assertEqual(combined['detections'], [])

    def test_missing_audio_is_never_reported_as_background(self):
        decisions = {'stable': background(), 'vocal': background(),
                     'heavy': result('stream_unavailable', 'invalid_samples')}
        combined = combine_decisions(decisions, ROUTES)
        self.assertEqual(combined['status'], 'stream_unavailable')
        self.assertEqual(combined['detections'], [])

    def test_an_uncertain_candidate_is_not_an_accepted_detection(self):
        uncertain = decide_scores([.51, .49], [CRY, 'background'],
                                  DecisionConfig(min_score=.7, min_margin=.1))
        combined = combine_decisions({'stable': background(), 'vocal': uncertain,
                                      'heavy': background()}, ROUTES)
        self.assertEqual(combined['status'], 'uncertain')
        self.assertEqual(combined['detections'], [])


class ExpertPolicyTests(unittest.TestCase):
    def setUp(self):
        self.metadata = {
            'stable': {'classes': [COUGH, 'Sneezing_Audios', 'background'],
                       'minimum_audio_seconds': .975},
            'vocal': {'classes': [CRY, COUGH, 'background'],
                      'minimum_audio_seconds': .25},
            'heavy': {'classes': [HEAVY, 'background'],
                      'minimum_audio_seconds': .25},
        }
        self.configs = {
            'stable': DecisionConfig(min_margin=.1, class_thresholds={COUGH: .8}),
            'vocal': DecisionConfig(min_margin=.1, class_thresholds={CRY: .7, COUGH: .6}),
            'heavy': DecisionConfig(min_margin=.1, class_thresholds={HEAVY: .55}),
        }
        self.scores = {'stable': np.array([.85, .05, .1]),
                       'vocal': np.array([.8, .1, .1]),
                       'heavy': np.array([.8, .2])}

    def test_standalone_decisions_are_unchanged_for_every_expert(self):
        decisions = apply_expert_scores(self.scores, self.metadata, self.configs, 1.0)
        for name, scores in self.scores.items():
            with self.subTest(expert=name):
                expected = decide_scores(scores, self.metadata[name]['classes'], self.configs[name])
                self.assertEqual(decisions[name], expected)

    def test_head_argmax_uses_unrouted_classes_without_promoting_runner_up(self):
        self.scores['vocal'] = np.array([.35, .60, .05])
        decisions = apply_expert_scores(self.scores, self.metadata, self.configs, 1.0)
        self.assertEqual(decisions['vocal']['label'], COUGH)
        self.assertEqual(decisions['vocal']['candidate'], COUGH)
        self.assertEqual(decisions['vocal']['scores'][CRY], .35)
        # Stable owns cough; vocal owns cry. Filtering happens only after argmax.
        combined = combine_decisions({'stable': background(), 'vocal': decisions['vocal'],
                                      'heavy': background()}, ROUTES)
        self.assertEqual(combined['detections'], [])
        self.assertEqual(combined['status'], 'uncertain')

    def test_short_audio_keeps_each_experts_original_minimum(self):
        decisions = apply_expert_scores(self.scores, self.metadata, self.configs, .5)
        self.assertEqual(decisions['stable']['status'], 'uncertain')
        self.assertEqual(decisions['stable']['reason'], 'audio_too_short_for_model')
        self.assertEqual(decisions['vocal']['label'], CRY)
        self.assertEqual(decisions['heavy']['label'], HEAVY)

    def test_audio_below_every_minimum_cannot_pass_despite_high_scores(self):
        decisions = apply_expert_scores(self.scores, self.metadata, self.configs, .20)
        self.assertTrue(all(d['status'] == 'uncertain' for d in decisions.values()))
        self.assertTrue(all(d['reason'] == 'audio_too_short_for_model' for d in decisions.values()))

    def test_original_per_label_cutoff_is_not_relaxed(self):
        self.scores['stable'] = np.array([.75, .10, .15])
        decisions = apply_expert_scores(self.scores, self.metadata, self.configs, 1.0)
        self.assertEqual(decisions['stable']['status'], 'uncertain')
        self.assertEqual(decisions['stable']['score'], .75)

    def test_original_margin_is_preserved_even_when_score_passes(self):
        self.configs['heavy'] = DecisionConfig(min_score=.5, min_margin=.2,
                                               class_thresholds={HEAVY: .55})
        self.scores['heavy'] = np.array([.56, .44])
        decisions = apply_expert_scores(self.scores, self.metadata, self.configs, 1.0)
        self.assertEqual(decisions['heavy']['status'], 'uncertain')

    def test_invalid_softmax_is_rejected_instead_of_renormalized(self):
        self.scores['heavy'] = np.array([.9, .9])
        with self.assertRaises(ValueError):
            apply_expert_scores(self.scores, self.metadata, self.configs, 1.0)


class CombinedSummaryTests(unittest.TestCase):
    def record(self, decisions):
        combined = combine_decisions(decisions, ROUTES)
        return dict(combined, labels=[d['label'] for d in combined['detections']], routes=ROUTES,
                    multiple_candidate_windows=int(combined['multiple_candidates']),
                    source='/tmp/example.wav', model_id='combined-v1',
                    duration_seconds=1.0, start_seconds=0.0, end_seconds=1.0,
                    windows=[dict(combined, start_seconds=0.0, end_seconds=1.0)])

    def test_summary_shows_all_accepted_sounds(self):
        text = format_combined_summary(self.record({'stable': accepted(COUGH),
                                                    'vocal': accepted(CRY),
                                                    'heavy': background()}))
        self.assertIn('Cough', text)
        self.assertIn('Cry', text)
        self.assertNotIn('100% confidence', text)

    def test_summary_preserves_uncertainty(self):
        text = format_combined_summary(self.record({'stable': background(), 'vocal': background(),
                                                    'heavy': result('uncertain', 'low_score_or_ambiguous')}))
        self.assertIn('uncertain', text.lower())

    def test_summary_cannot_inject_terminal_controls_through_filename(self):
        record = self.record({name: background() for name in ('stable', 'vocal', 'heavy')})
        record['source'] = '/tmp/recording\x1b[31m\r.wav'
        text = format_combined_summary(record)
        self.assertNotIn('\x1b', text)
        self.assertNotIn('\r', text)


class CombinedSignalAndSharedFeatureTests(unittest.TestCase):
    def backend(self):
        # Keep these as runtime tests without importing or allocating TensorFlow.
        backend = CombinedBackend.__new__(CombinedBackend)
        backend.metadata = {
            'stable': {'classes': [COUGH, 'background'], 'minimum_audio_seconds': .975},
            'vocal': {'classes': [CRY, 'background'], 'minimum_audio_seconds': .25},
            'heavy': {'classes': [HEAVY, 'background'], 'minimum_audio_seconds': .25},
        }
        backend.configs = {name: DecisionConfig() for name in backend.metadata}
        backend.bundle = {'routes': ROUTES}
        backend.loaded = True
        backend.load = Mock()
        backend.tf = SimpleNamespace(float32=np.float32,
                                     convert_to_tensor=lambda value, dtype: np.asarray(value, dtype=dtype))
        # Nonconstant frame features catch accidental mean-only or reordered pooling.
        self.frames = np.stack((np.arange(1024, dtype=np.float32),
                                np.arange(1024, dtype=np.float32) / 2))
        backend.encoder = Mock(return_value=(None, SimpleNamespace(numpy=lambda: self.frames), None))
        backend.encoder_calls = 0
        backend.heads = {name: Mock(return_value=SimpleNamespace(numpy=lambda: np.array([[.9, .1]])))
                         for name in backend.metadata}
        return backend

    @staticmethod
    def active(seconds=1, sr=16000):
        return (.1 * np.sin(2 * np.pi * 200 * np.arange(round(seconds * sr)) / sr)).astype(np.float32)

    def test_quiet_audio_does_not_load_or_call_any_model(self):
        backend = self.backend()
        decision = backend.classify(np.zeros(16000, dtype=np.float32), 16000)
        self.assertEqual(decision['reason'], 'silence')
        backend.load.assert_not_called()
        backend.encoder.assert_not_called()
        for head in backend.heads.values():
            head.assert_not_called()

    def test_bad_original_channel_cannot_be_hidden_by_a_valid_other_channel(self):
        backend = self.backend()
        raw = np.column_stack((self.active(), np.full(16000, np.nan, dtype=np.float32)))
        decision = backend.classify(raw, 16000)
        self.assertEqual(decision['status'], 'stream_unavailable')
        self.assertFalse(decision['coverage_complete'])
        backend.load.assert_not_called()
        backend.encoder.assert_not_called()

    def test_antiphase_stereo_is_uncertain_instead_of_quiet(self):
        backend = self.backend()
        signal = self.active()
        decision = backend.classify(np.column_stack((signal, -signal)), 16000)
        self.assertEqual(decision['status'], 'uncertain')
        self.assertEqual(decision['experts']['stable']['reason'], 'stereo_cancellation_or_invalid_downmix')
        backend.load.assert_not_called()
        backend.encoder.assert_not_called()

    def test_audio_below_all_minimums_avoids_encoder_work(self):
        backend = self.backend()
        decision = backend.classify(self.active(.125), 16000)
        self.assertEqual(decision['status'], 'uncertain')
        backend.load.assert_not_called()
        backend.encoder.assert_not_called()

    def test_one_encoder_call_supplies_identical_unchanged_features_to_all_heads(self):
        from clinical_ears.event_features import pool_event_embeddings, prepare_event_audio
        backend = self.backend()
        signal = self.active()
        decision = backend.classify(signal, 16000)
        self.assertEqual(backend.encoder_calls, 1)
        backend.encoder.assert_called_once()
        np.testing.assert_array_equal(backend.encoder.call_args.args[0], prepare_event_audio(signal, 16000))
        expected = pool_event_embeddings(self.frames)[None, :]
        for head in backend.heads.values():
            head.assert_called_once()
            np.testing.assert_array_equal(head.call_args.args[0], expected)
            self.assertFalse(head.call_args.kwargs['training'])
        self.assertEqual({d['label'] for d in decision['detections']}, set(ROUTES))

    def test_shared_extraction_does_not_raise_short_expert_minimum_to_core_minimum(self):
        backend = self.backend()
        decision = backend.classify(self.active(.5), 16000)
        self.assertEqual(backend.encoder_calls, 1)
        self.assertEqual(decision['experts']['stable']['reason'], 'audio_too_short_for_model')
        self.assertEqual({d['label'] for d in decision['detections']}, {CRY, HEAVY})


    def test_core_sample_count_boundary_matches_standalone_at_11025_hz(self):
        from clinical_ears.runtime import classify
        sr = 11025
        for sample_count, expected in ((10749, 'target_detected'), (10748, 'uncertain')):
            with self.subTest(sample_count=sample_count):
                backend = self.backend()
                raw = self.active(1, sr)[:sample_count]
                standalone = SimpleNamespace(metadata=backend.metadata['stable'],
                    predict=Mock(return_value=(np.array([.9, .1]), [COUGH, 'background'])))
                reference = classify(raw, sr, standalone, backend.configs['stable'])
                combined = backend.classify(raw, sr)['experts']['stable']
                self.assertEqual(reference['status'], expected)
                for key in ('status', 'reason', 'label', 'scores'):
                    self.assertEqual(combined[key], reference[key])
                self.assertEqual(backend.encoder_calls, 1)

    def test_quarter_second_sample_boundary_preserves_standalone_and_lazy_gate(self):
        from clinical_ears.runtime import classify
        sr = 11025
        for sample_count, expected in ((2756, 'target_detected'), (2755, 'uncertain')):
            with self.subTest(sample_count=sample_count):
                backend = self.backend()
                raw = self.active(1, sr)[:sample_count]
                standalone = SimpleNamespace(metadata=backend.metadata['heavy'],
                    predict=Mock(return_value=(np.array([.9, .1]), [HEAVY, 'background'])))
                reference = classify(raw, sr, standalone, backend.configs['heavy'])
                combined = backend.classify(raw, sr)['experts']['heavy']
                self.assertEqual(reference['status'], expected)
                for key in ('status', 'reason', 'label', 'scores'):
                    self.assertEqual(combined[key], reference[key])
                self.assertEqual(backend.encoder_calls, int(sample_count == 2756))
                if sample_count == 2755:
                    backend.load.assert_not_called()


class CombinedDispatchTests(unittest.TestCase):
    def test_cli_combined_uses_combined_path_and_keeps_json_only(self):
        from clinical_ears.__main__ import main
        record = {'status': 'uncertain', 'reason': 'unresolved_audio_segments'}
        with patch('clinical_ears.combined.analyze_combined', return_value=record) as analyze, \
             patch('clinical_ears.runtime.emit') as emit, \
             patch('clinical_ears.combined.format_combined_summary') as summary, \
             patch('clinical_ears.__main__.final_selection', return_value=False):
            self.assertEqual(main(['combined', 'recording.wav', '--json-only']), 0)
        args = analyze.call_args.args[0]
        self.assertEqual(args.audio, Path('recording.wav'))
        self.assertEqual(args.recording_type, 'ambient')
        emit.assert_called_once_with(record, None)
        summary.assert_not_called()

    def test_cli_combined_passes_chest_mode_and_explicit_readable_summary(self):
        from clinical_ears.__main__ import main
        record = {'status': 'uncertain', 'combined_interface': 'combined-v1'}
        output = io.StringIO()
        with patch('clinical_ears.combined.analyze_combined', return_value=record) as analyze, \
             patch('clinical_ears.runtime.emit') as emit, \
             patch('clinical_ears.combined.format_combined_summary', return_value='Readable result') as summary, \
             patch('sys.stdout', output), patch('clinical_ears.__main__.final_selection', return_value=False):
            self.assertEqual(main(['combined', 'chest.wav', '--recording-type', 'auscultation', '--summary']), 0)
        self.assertEqual(analyze.call_args.args[0].recording_type, 'auscultation')
        emit.assert_called_once_with(record, None)
        summary.assert_called_once_with(record)
        self.assertEqual(output.getvalue(), 'Readable result\n')

    def test_explicit_chest_mode_only_calls_pinned_respiratory_backend(self):
        args = SimpleNamespace(audio=Path('chest.wav'), recording_type='auscultation',
                               yamnet_dir=Path('/tmp/verified-yamnet'))
        respiratory_result = {'status': 'uncertain', 'analysis_type': 'experimental_respiratory_auscultation'}
        with patch('clinical_ears.resources.guard'), \
             patch('clinical_ears.combined.CombinedBackend', side_effect=AssertionError('Ambient backend must not load')) as ambient, \
             patch('clinical_ears.respiratory.analyze_respiratory', return_value=respiratory_result) as respiratory:
            record = analyze_combined(args)
        ambient.assert_not_called()
        respiratory.assert_called_once()
        passed = respiratory.call_args.args[0]
        self.assertEqual(passed.audio, args.audio)
        self.assertEqual(passed.recording_type, 'auscultation')
        self.assertEqual(passed.yamnet_dir, args.yamnet_dir)
        self.assertEqual(passed.model_dir, ROOT / read_bundle()['auscultation']['directory'])
        self.assertEqual(record['combined_interface'], 'combined-v1')
        self.assertEqual(record['analysis_type'], 'experimental_respiratory_auscultation')


class CombinedBundleTests(unittest.TestCase):
    def copy_bundle(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        bundle = json.loads((DEFAULT_BUNDLE / 'ensemble.json').read_text())
        paths = [DEFAULT_BUNDLE.relative_to(ROOT)]
        paths.extend(Path(spec['directory']) for spec in bundle['experts'].values())
        if 'auscultation' in bundle:
            paths.append(Path(bundle['auscultation']['directory']))
        for path in paths:
            shutil.copytree(ROOT / path, root / path)
        return root, root / DEFAULT_BUNDLE.relative_to(ROOT), bundle

    def test_actual_bundle_loads_without_importing_tensorflow(self):
        with patch('clinical_ears.combined.tensorflow', side_effect=AssertionError('Unexpected model load')):
            bundle = read_bundle()
        self.assertEqual(bundle['model_id'], 'combined-v1')
        self.assertEqual(bundle['routes'][HEAVY], 'heavy-breathing-v1')
        self.assertEqual(bundle['routes'][COUGH], 'nonverbal-v1')

    def test_tampered_expert_artifact_is_rejected(self):
        root, directory, bundle = self.copy_bundle()
        expert = root / bundle['experts']['heavy-breathing-v1']['directory']
        meta = json.loads((expert / 'metadata.json').read_text())
        (expert / meta['model_file']).write_bytes(b'corrupt head')
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
            read_bundle(directory, root)

    def test_threshold_file_cannot_override_locked_policy(self):
        root, directory, bundle = self.copy_bundle()
        expert = root / bundle['experts']['heavy-breathing-v1']['directory']
        (expert / 'thresholds.json').write_text(json.dumps({HEAVY: 0, 'background': 0}))
        with self.assertRaisesRegex(ValueError, 'Thresholds do not match'):
            read_bundle(directory, root)

    def test_route_cannot_reference_an_unregistered_expert(self):
        root, directory, bundle = self.copy_bundle()
        bundle['routes']['Unknown_Audios'] = 'unregistered'
        (directory / 'ensemble.json').write_text(json.dumps(bundle))
        with self.assertRaises(ValueError):
            read_bundle(directory, root)

    def test_expert_path_cannot_escape_models(self):
        root, directory, bundle = self.copy_bundle()
        bundle['experts']['heavy-breathing-v1']['directory'] = '../outside'
        (directory / 'ensemble.json').write_text(json.dumps(bundle))
        with self.assertRaisesRegex(ValueError, 'inside models'):
            read_bundle(directory, root)


if __name__ == '__main__':
    unittest.main()
