"""Plain-English CLI summaries must preserve machine-readable prediction output."""
import copy
import io
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from clinical_ears.__main__ import main
from clinical_ears.console import format_analysis_summary, should_show_summary
from dashboard.server import Predictor


class ConsoleOutput(io.StringIO):
    def __init__(self, terminal=False):
        super().__init__()
        self.terminal = terminal

    def isatty(self):
        return self.terminal


def analysis_record():
    return {
        'status': 'target_detected', 'reason': 'experimental_timeline_candidates',
        'label': 'Coughing_Audios', 'score': .96, 'scores': {},
        'probability_calibrated': False, 'analysis_version': 2,
        'model_id': 'nonverbal-v1', 'duration_seconds': 20.0,
        'audio_state': 'target_activity',
        'events': [
            {'label': 'Coughing_Audios', 'start_seconds': 2.0, 'end_seconds': 3.0,
             'score': .96, 'source': 'acoustic_window_bout', 'experimental': True},
            {'label': 'Coughing_Audios', 'start_seconds': 7.0, 'end_seconds': 8.0,
             'score': .92, 'source': 'acoustic_window_bout', 'experimental': True}],
        'episodes': [
            {'label': 'Coughing_Audios', 'kind': 'repeated', 'event_count': 2,
             'start_seconds': 2.0, 'end_seconds': 8.0, 'duration_seconds': 6.0,
             'active_seconds': 2.0, 'experimental': True}],
        'help_calls': [], 'speech': {'status': 'experimental', 'language': 'English'},
        'summary': {'event_count': 2, 'repeated_episode_count': 1,
                    'sustained_episode_count': 0, 'help_call_count': 0,
                    'quiet_seconds': 4.0, 'background_seconds': 12.0,
                    'uncertain_seconds': 2.0, 'unavailable_seconds': 0.0,
                    'target_activity_seconds': 2.0},
        'temporal': {'status': 'experimental', 'resolution_seconds': 1.0,
                     'count_unit': 'Separated acoustic bouts; not individual coughs'},
        'windows': [], 'pretrained_context_scores': {}, 'capabilities': [], 'warnings': []}


class SummarySemanticsTests(unittest.TestCase):
    def test_only_accepted_events_are_described_as_sounds(self):
        record = analysis_record()
        record['candidate'] = 'UNACCEPTED_CANDIDATE_ONLY'
        record['scores'] = {'UNACCEPTED_SCORE_ONLY': .99}
        record['windows'] = [{'status': 'uncertain', 'candidate': 'UNACCEPTED_WINDOW_ONLY', 'score': .99}]
        record['pretrained_context_scores'] = {'PRETRAINED_INDICATOR_ONLY': .999}
        record['capabilities'] = [{'label': 'UNAVAILABLE_CAPABILITY_ONLY', 'status': 'needs_data'}]
        original = copy.deepcopy(record)
        text = format_analysis_summary(record)
        self.assertIn('cough', text.lower())
        self.assertIn('nonverbal-v1', text)
        self.assertRegex(text.lower(), r'region|bout')
        self.assertRegex(text.lower(), r'approximate|experimental')
        for sentinel in ('UNACCEPTED_CANDIDATE_ONLY', 'UNACCEPTED_SCORE_ONLY',
                         'UNACCEPTED_WINDOW_ONLY', 'PRETRAINED_INDICATOR_ONLY',
                         'UNAVAILABLE_CAPABILITY_ONLY'):
            self.assertNotIn(sentinel, text)
        self.assertEqual(record, original, 'Formatting must not mutate the original JSON record')

    def test_quiet_background_uncertainty_and_invalid_input_remain_distinct(self):
        rendered = []
        for state, status, reason, word in (
            ('quiet', 'no_target_detected', 'silence', 'quiet'),
            ('background', 'no_target_detected', 'trained_background_class', 'background'),
            ('uncertain', 'uncertain', 'unresolved_audio_segments', 'uncertain'),
            ('unavailable', 'stream_unavailable', 'invalid_audio_segments', 'unavailable')):
            record = analysis_record()
            record.update(status=status, reason=reason, audio_state=state, label=None,
                          score=None, events=[], episodes=[], help_calls=[])
            record['summary'] = {key: 0 for key in record['summary']}
            record['summary'][state + '_seconds'] = 20.0
            text = format_analysis_summary(record).lower()
            with self.subTest(state=state):
                self.assertIn(word, text)
                self.assertRegex(text, r'detected (?:sound )?(?:regions|bouts):\s*0')
                self.assertNotRegex(text, r'result:\s*detected:\s*cough')
            rendered.append(text)
        self.assertEqual(len(set(rendered)), 4)

    def test_unavailable_speech_is_not_reported_as_a_successful_negative_check(self):
        record = analysis_record()
        record['speech'] = {'status': 'unavailable', 'reason': 'Optional speech model not installed'}
        unavailable = format_analysis_summary(record).lower()
        record['speech'] = {'status': 'disabled'}
        disabled = format_analysis_summary(record).lower()
        record['speech'] = {'status': 'experimental', 'language': 'English'}
        checked = format_analysis_summary(record).lower()
        self.assertIn('unavailable', unavailable)
        self.assertIn('disabled', disabled)
        self.assertNotEqual(unavailable, checked)
        self.assertNotEqual(disabled, checked)
        self.assertRegex(checked, r'(?:no|none)[^\n]*(?:request|phrase)|(?:request|phrase)[^\n]*(?:no|none|0)')

    def test_request_matches_keep_only_the_matched_phrase(self):
        record = analysis_record()
        record['speech']['transcript'] = 'PRIVATE_UNRELATED_TRANSCRIPT'
        record['help_calls'] = [{'label': 'Assistance_request', 'phrase': 'call a nurse',
                                 'start_seconds': 11.2, 'end_seconds': 12.1, 'score': .95,
                                 'source': 'vosk_english_request_rule', 'experimental': True}]
        record['summary']['help_call_count'] = 1
        text = format_analysis_summary(record)
        self.assertIn('call a nurse', text.lower())
        self.assertNotIn('PRIVATE_UNRELATED_TRANSCRIPT', text)

    def test_episode_kinds_come_from_saved_groups_without_recounting_windows(self):
        record = analysis_record()
        record['episodes'].append({'label': 'Sneezing_Audios', 'kind': 'sustained',
                                   'event_count': 1, 'start_seconds': 13.0, 'end_seconds': 18.0,
                                   'duration_seconds': 5.0, 'active_seconds': 5.0, 'experimental': True})
        record['summary']['sustained_episode_count'] = 1
        text = format_analysis_summary(record).lower()
        self.assertIn('repeated', text)
        self.assertIn('sustained', text)
        self.assertRegex(text, r'region|bout')
        # Two accepted regions without a saved episode must not imply repetition.
        record['episodes'] = []
        record['summary']['repeated_episode_count'] = 0
        record['summary']['sustained_episode_count'] = 0
        without_groups = format_analysis_summary(record).lower()
        self.assertNotRegex(without_groups, r'(?:repeated|sustained)[^\n]*[1-9][0-9]* (?:episode|group)')

    def test_partial_invalid_warning_survives_an_accepted_target(self):
        record = analysis_record()
        record['summary']['unavailable_seconds'] = 2.0
        record['warnings'] = ['Some audio is invalid or unavailable. Results cover valid regions only.']
        text = format_analysis_summary(record).lower()
        self.assertIn('cough', text)
        self.assertRegex(text, r'invalid|unavailable')


class SummaryCompatibilityTests(unittest.TestCase):
    def setUp(self):
        # Preserve coverage for the archived single-head analysis interface.
        root = Path(__file__).resolve().parents[1]
        for target, value in [('clinical_ears.__main__.final_selection', False),
                              ('clinical_ears.__main__.selected_model', root / 'models/nonverbal-v1')]:
            mock = patch(target, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)

    def test_summary_selection_respects_terminal_force_and_json_only(self):
        for terminal, forced, json_only, expected in (
            (True, False, False, True), (False, False, False, False),
            (False, True, False, True), (True, False, True, False),
            (False, False, True, False)):
            with self.subTest(terminal=terminal, forced=forced, json_only=json_only):
                args = SimpleNamespace(summary=forced, json_only=json_only)
                self.assertEqual(should_show_summary(args, ConsoleOutput(terminal)), expected)

    def run_analyze(self, arguments=(), terminal=False, record=None):
        record = record if record is not None else analysis_record()
        output = ConsoleOutput(terminal)
        with patch('sys.stdout', output), patch('clinical_ears.resources.guard'), \
             patch('clinical_ears.analysis.analyze_file', return_value=record) as analyze:
            status = main(['analyze', 'unused.wav', *arguments])
        self.assertEqual(status, 0)
        analyze.assert_called_once()
        lines = output.getvalue().splitlines()
        raw = json.loads(lines[0])
        self.assertEqual({k: v for k, v in raw.items() if k != 'timestamp'}, record)
        return record, raw, '\n'.join(lines[1:]).strip(), output.getvalue()

    def test_terminal_keeps_long_json_then_adds_the_readable_summary(self):
        record, _, trailing, _ = self.run_analyze(terminal=True)
        self.assertEqual(trailing, format_analysis_summary(record).strip())
        self.assertTrue(trailing)

    def test_redirected_default_stays_exactly_one_json_line(self):
        _, _, trailing, output = self.run_analyze(terminal=False)
        self.assertEqual(trailing, '')
        self.assertEqual(len(output.splitlines()), 1)

    def test_force_summary_works_when_redirected(self):
        record, _, trailing, _ = self.run_analyze(['--summary'], terminal=False)
        self.assertEqual(trailing, format_analysis_summary(record).strip())
        self.assertTrue(trailing)

    def test_json_only_suppresses_summary_in_a_terminal(self):
        _, _, trailing, output = self.run_analyze(['--json-only'], terminal=True)
        self.assertEqual(trailing, '')
        self.assertEqual(len(output.splitlines()), 1)

    def test_saved_jsonl_contains_no_summary_even_when_console_summary_is_forced(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / 'analysis.jsonl'
            _, raw, trailing, _ = self.run_analyze(['--summary', '--output', str(destination)])
            lines = destination.read_text().splitlines()
        self.assertTrue(trailing)
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0]), raw)

    def test_summary_and_json_only_flags_are_mutually_exclusive(self):
        with patch('sys.stderr', new_callable=io.StringIO), \
             patch('clinical_ears.analysis.analyze_file') as analyze, \
             self.assertRaises(SystemExit) as raised:
            main(['analyze', 'unused.wav', '--summary', '--json-only'])
        self.assertEqual(raised.exception.code, 2)
        analyze.assert_not_called()

    def test_dashboard_capture_receives_unchanged_machine_readable_analysis(self):
        record = analysis_record()
        captured = []
        def run_captured(command, **kwargs):
            self.assertTrue(kwargs['capture_output'])
            self.assertTrue(kwargs['text'])
            output = ConsoleOutput(False)
            with patch('sys.stdout', output):
                status = main(command[3:])
            captured.append(output.getvalue())
            return subprocess.CompletedProcess(command, status, output.getvalue(), '')
        root = Path(__file__).resolve().parents[1]
        predictor = Predictor(root, root / 'models/nonverbal-v1', root / '.cache/yamnet')
        info = SimpleNamespace(format='WAV', duration=20, channels=1)
        with patch('soundfile.info', return_value=info), \
             patch('clinical_ears.resources.guard'), \
             patch('clinical_ears.analysis.analyze_file', return_value=record), \
             patch('dashboard.server.subprocess.run', side_effect=run_captured):
            records = predictor(Path('unused.wav'))
        self.assertEqual(len(records), 1)
        self.assertEqual({k: v for k, v in records[0].items() if k != 'timestamp'}, record)
        self.assertEqual(len(captured[0].splitlines()), 1)


if __name__ == '__main__':
    unittest.main()
