"""Opt-in auscultation inference; separate from bedside microphone models."""
import json
import math
import os
from pathlib import Path

for _variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                  'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_variable, '1')

import numpy as np

from clinical_ears.artifacts import sha256_file
from clinical_ears.core import DecisionConfig, inspect_audio
from clinical_ears.resources import guard
from clinical_ears.respiratory_features import SILENCE_DBFS, NoUsableRespiratorySignal
from clinical_ears.selection import ROOT

DEFAULT_MODEL = ROOT / 'models/respiratory-v1'
WINDOW_SECONDS = 5.0
MAX_FILE_SECONDS = 1800.0
DISPLAY = {'crackle': 'Crackles', 'wheeze': 'Wheezing'}
CLASSES = ['normal', 'crackle', 'wheeze', 'both']
LIMITATION = ('Experimental detector for chest/tracheal auscultation recordings. '
              'Not validated for a room microphone or for diagnosing disease.')


def _number(value, name, minimum=None, maximum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise ValueError(name + ' must be a finite number')
    value = float(value)
    if not math.isfinite(value) or (minimum is not None and value < minimum) or (maximum is not None and value > maximum):
        raise ValueError(name + ' is outside the supported range')
    return value


def _checked_file(directory, name, digest):
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError('Respiratory artifact filename must be a plain filename')
    path = (directory / name).resolve()
    if not path.is_relative_to(directory) or not path.is_file():
        raise ValueError('Missing or invalid respiratory artifact: ' + name)
    if not isinstance(digest, str) or len(digest) != 64 or sha256_file(path) != digest:
        raise ValueError('Respiratory artifact checksum mismatch: ' + name)
    return path


def _validate_policy(policy, targets):
    if not isinstance(policy, dict):
        raise ValueError('Respiratory decision policy must be a JSON object')
    expected = {'schema_version': 1, 'fit_split': 'policy_val',
                'probability_calibrated': False, 'silence_dbfs': SILENCE_DBFS}
    for key, value in expected.items():
        if policy.get(key) != value:
            raise ValueError('Incompatible respiratory policy: ' + key)
    if policy.get('test_used_for_selection') is not False:
        raise ValueError('Respiratory policy must not use test data for selection')
    thresholds = policy.get('thresholds')
    if not isinstance(thresholds, dict) or set(thresholds) != set(targets):
        raise ValueError('Respiratory policy targets do not match the model')
    for target in targets:
        bounds = thresholds[target]
        if not isinstance(bounds, dict) or set(bounds) != {'positive', 'negative'}:
            raise ValueError('Each respiratory target needs positive and negative cutoffs')
        positive, negative = bounds['positive'], bounds['negative']
        if positive is not None:
            _number(positive, target + ' positive cutoff')
        if negative is not None:
            _number(negative, target + ' negative cutoff')
        if positive is not None and negative is not None and negative >= positive:
            raise ValueError('Respiratory positive and negative cutoffs must not overlap')


def _research_status(directory, artifact_digest, policy_digest):
    """Read an optional post-test release assessment bound to frozen artifacts."""
    path = directory / 'research_status.json'
    if not path.exists():
        return None
    if not path.resolve().is_relative_to(directory):
        raise ValueError('Research status card must remain inside its model bundle')
    status = json.loads(path.read_text())
    if (not isinstance(status, dict) or type(status.get('schema_version')) is not int
            or status['schema_version'] != 1
            or status.get('readiness') != 'insufficient_held_out_performance'):
        raise ValueError('Unsupported respiratory research status card')
    if (status.get('artifact_sha256') != artifact_digest
            or status.get('decision_policy_sha256') != policy_digest):
        raise ValueError('Research status card does not match the frozen artifact and policy')
    message, evidence = status.get('message'), status.get('evidence')
    if (not isinstance(message, str) or not message.strip() or len(message) > 2000
            or not isinstance(evidence, str) or not evidence
            or Path(evidence).is_absolute() or '..' in Path(evidence).parts):
        raise ValueError('Research status card requires a message and repository-relative evidence')
    return status


class RespiratoryBackend:
    """Verify a whitelisted numeric head, feature contract, and locked policy."""
    def __init__(self, model_dir=DEFAULT_MODEL, yamnet_dir=None, activity_monitor=False):
        from clinical_ears import respiratory_features as spectral
        self.model_dir = Path(model_dir).resolve()
        self.metadata = json.loads((self.model_dir / 'metadata.json').read_text())
        if not isinstance(self.metadata, dict):
            raise ValueError('Respiratory metadata must be a JSON object')
        if self.metadata.get('test_used_for_selection') is not False:
            raise ValueError('Respiratory metadata must not use test data for selection')
        pipeline = self.metadata.get('feature_pipeline')
        if pipeline == spectral.FEATURE_PIPELINE:
            features = spectral
            if self.metadata.get('classifier', 'rbf-two-target-v1') != 'rbf-two-target-v1':
                raise ValueError('Incompatible respiratory spectral classifier')
            self.load_artifact = spectral.load_svm
            self.model_margins = spectral.svm_margins
            self.extract_features = spectral.extract_features
        else:
            from clinical_ears import respiratory_fusion_features as fusion
            if (pipeline != fusion.FEATURE_PIPELINE or self.metadata.get('classifier') != fusion.CLASSIFIER
                    or self.metadata.get('preprocessing') != fusion.PREPROCESSING
                    or self.metadata.get('backbone_sha256') != fusion.BACKBONE_SHA256):
                raise ValueError('Incompatible respiratory fusion feature/classifier contract')
            features = fusion
            self.load_artifact = fusion.load_linear
            self.model_margins = fusion.linear_margins
            self.feature_extractor = fusion.FrozenFeatureExtractor(
                yamnet_dir or ROOT / '.cache/yamnet', self.metadata['backbone_sha256'], activity_monitor)
            self.extract_features = self.feature_extractor.extract_features
        self.features = features
        expected = {'schema_version': 1, 'status': 'complete',
                    'recording_domain': 'auscultation',
                    'feature_pipeline': features.FEATURE_PIPELINE,
                    'feature_dim': features.FEATURE_DIM,
                    'sample_rate': features.SAMPLE_RATE,
                    'min_seconds': features.MIN_SECONDS,
                    'max_seconds': features.MAX_SECONDS,
                    'silence_dbfs': features.SILENCE_DBFS,
                    'targets': list(features.TARGETS), 'classes': CLASSES}
        for key, value in expected.items():
            if self.metadata.get(key) != value:
                raise ValueError('Incompatible respiratory metadata: ' + key)
        self.targets = tuple(features.TARGETS)
        hashes = self.metadata.get('artifact_sha256')
        if not isinstance(hashes, dict):
            raise ValueError('Respiratory artifact_sha256 must be a checksum map')
        filename = self.metadata.get('artifact_file', 'artifact.npz')
        self.artifact_digest = hashes.get(filename)
        self.artifact_path = _checked_file(self.model_dir, filename, self.artifact_digest)
        policy_path = _checked_file(self.model_dir, 'decision_policy.json',
                                    self.metadata.get('decision_policy_sha256'))
        self.policy = json.loads(policy_path.read_text())
        _validate_policy(self.policy, self.targets)
        self.research_status = _research_status(self.model_dir, self.artifact_digest,
                                                self.metadata['decision_policy_sha256'])
        self.config = DecisionConfig(silence_dbfs=self.policy['silence_dbfs'])
        self.artifact = None

    def predict(self, audio, sample_rate):
        if self.artifact is None:
            _checked_file(self.model_dir, self.artifact_path.name, self.artifact_digest)
            self.artifact = self.load_artifact(self.artifact_path)
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            features = self.extract_features(audio, sample_rate)
            margins = np.asarray(self.model_margins(features[None, :], self.artifact), dtype=float)
        if margins.shape != (1, len(self.targets)) or not np.isfinite(margins).all():
            raise ValueError('Respiratory model returned invalid signed margins')
        states = np.asarray(self.features.classify_margins(margins, self.policy))
        if states.shape != margins.shape or not np.isin(states, (-1, 0, 1)).all():
            raise ValueError('Respiratory policy returned invalid findings')
        findings = {target: {'state': {1: 'present', 0: 'absent', -1: 'uncertain'}[int(state)],
                             'signed_margin': float(margin)}
                    for target, state, margin in zip(self.targets, states[0], margins[0])}
        accepted = [target for target in self.targets if findings[target]['state'] == 'present']
        uncertain = [target for target in self.targets if findings[target]['state'] == 'uncertain']
        if accepted:
            status = 'target_detected'
            reason = 'positive_finding_other_uncertain' if uncertain else 'locked_policy_positive'
            label = 'both' if len(accepted) == 2 else accepted[0]
        elif uncertain:
            status, reason, label = 'uncertain', 'unresolved_respiratory_findings', None
        else:
            status, reason, label = 'no_wheeze_crackle_detected', 'locked_policy_both_negative', 'normal'
        return dict(status=status, reason=reason, label=label, accepted_findings=accepted,
                    findings=findings, probability_calibrated=False)


def _input_decision(raw, sample_rate, backend):
    """Gate original channels before resampling/normalization, using a digital floor."""
    checks = [inspect_audio(raw[:, i], sample_rate, config=backend.config)
              for i in range(raw.shape[1])]
    invalid = next((item for item in checks if item and item['status'] == 'stream_unavailable'), None)
    if invalid:
        return dict(status='invalid_audio', reason=invalid['reason'], label=None,
                    accepted_findings=[], findings={}, probability_calibrated=False)
    if all(item and item['reason'] == 'silence' for item in checks):
        return dict(status='quiet', reason='near_digital_silence', label=None,
                    accepted_findings=[], findings={}, probability_calibrated=False)
    mono = raw.mean(axis=1, dtype=np.float64).astype(np.float32)
    if raw.shape[1] == 2 and inspect_audio(mono, sample_rate, config=backend.config):
        return dict(status='uncertain', reason='stereo_cancellation_or_invalid_downmix', label=None,
                    accepted_findings=[], findings={}, probability_calibrated=False)
    if len(mono) / sample_rate < backend.features.MIN_SECONDS:
        return dict(status='uncertain', reason='audio_too_short_for_model', label=None,
                    accepted_findings=[], findings={}, probability_calibrated=False)
    try:
        return backend.predict(mono, sample_rate)
    except NoUsableRespiratorySignal as error:
        return dict(status='invalid_audio', reason=str(error), label=None,
                    accepted_findings=[], findings={}, probability_calibrated=False)


def analyze_respiratory(args):
    """Analyze at most thirty minutes using bounded sequential disk reads.

    Explicit start/end cropping selects one segment up to the feature limit;
    otherwise adjacent five-second windows are used. Neither implies manually
    annotated respiratory cycles or validated sound-event localization.
    """
    import soundfile as sf
    if getattr(args, 'recording_type', None) != 'auscultation':
        raise ValueError('Respiratory inference requires --recording-type auscultation')
    activity_monitor = getattr(args, 'activity_monitor', False)
    guard(activity_monitor)
    backend = RespiratoryBackend(getattr(args, 'model_dir', None) or DEFAULT_MODEL,
                                 getattr(args, 'yamnet_dir', None), activity_monitor)
    start_arg, end_arg = getattr(args, 'start', None), getattr(args, 'end', None)
    start_seconds = _number(0.0 if start_arg is None else start_arg, '--start', minimum=0)
    if end_arg is not None:
        _number(end_arg, '--end', minimum=0)
    with sf.SoundFile(args.audio) as source:
        sample_rate, total_frames = source.samplerate, len(source)
        if source.channels not in (1, 2) or not 4000 <= sample_rate <= 192000:
            raise ValueError('Respiratory input requires mono/stereo audio at 4–192 kHz')
        file_duration = total_frames / sample_rate
        end_seconds = file_duration if end_arg is None else float(end_arg)
        if not 0 <= start_seconds < end_seconds <= file_duration:
            raise ValueError('Require 0 <= --start < --end <= the recording duration; empty audio is invalid')
        selected_seconds = end_seconds - start_seconds
        if selected_seconds > MAX_FILE_SECONDS:
            raise ValueError('Select at most 1800 seconds with --start and --end')
        explicit = start_arg is not None or end_arg is not None
        if explicit and selected_seconds > backend.features.MAX_SECONDS:
            raise ValueError(f'An explicit segment must be at most {backend.features.MAX_SECONDS:g} seconds; '
                             'omit --start/--end to analyze a longer file in five-second windows')
        first, stop = round(start_seconds * sample_rate), round(end_seconds * sample_rate)
        if first >= stop:
            raise ValueError('Selected interval contains no audio samples')
        window_frames = stop - first if explicit else round(WINDOW_SECONDS * sample_rate)
        windows = []
        for start in range(first, stop, window_frames):
            guard(activity_monitor)
            end = min(start + window_frames, stop)
            source.seek(start)
            raw = source.read(end - start, dtype='float32', always_2d=True)
            if len(raw) != end - start:
                raise ValueError('Recording ended before the selected interval')
            decision = _input_decision(raw, sample_rate, backend)
            windows.append(dict(start_seconds=start / sample_rate, end_seconds=end / sample_rate, **decision))
    states = ('target_detected', 'no_wheeze_crackle_detected', 'quiet', 'uncertain', 'invalid_audio')
    durations = {state: round(sum(w['end_seconds'] - w['start_seconds']
                                  for w in windows if w['status'] == state), 6) for state in states}
    accepted = [target for target in backend.targets if any(target in w['accepted_findings'] for w in windows)]
    status = next((state for state in ('target_detected', 'invalid_audio', 'uncertain',
                                      'no_wheeze_crackle_detected', 'quiet') if durations[state]), 'invalid_audio')
    positive_enabled = {target: backend.policy['thresholds'][target]['positive'] is not None
                        for target in backend.targets}
    research_status = backend.research_status
    warnings = [LIMITATION]
    if research_status:
        warnings.insert(0, research_status['message'])
    for target, enabled in positive_enabled.items():
        if not enabled:
            warnings.append(target.capitalize() + " positive detection is disabled by this model's validation policy.")
    if not explicit:
        warnings.append('Five-second windows are not expert-annotated breathing cycles; '
                        'the cycle-based evaluation does not validate these window timings.')
    if durations['invalid_audio']:
        warnings.append('Some audio is invalid. Findings cover valid regions only.')
    if any(any(f['state'] == 'uncertain' for f in w['findings'].values())
           for w in windows if w['status'] == 'target_detected'):
        warnings.append('At least one detected region has an unresolved second finding; '
                        'that finding is not absent and is not counted as present.')
    return dict(analysis_type='experimental_respiratory_auscultation', schema_version=1,
                status=status, model_id=backend.model_dir.name, source=str(Path(args.audio).resolve()),
                recording_type='auscultation', trained_domain='chest_or_tracheal_auscultation',
                probability_calibrated=False, positive_detection_enabled=positive_enabled,
                research_status=research_status,
                normal_class_meaning='Neither annotated wheeze nor crackle; not a health assessment or ambient background',
                quality='partial_invalid' if durations['invalid_audio'] else 'valid',
                file_duration_seconds=file_duration, start_seconds=first / sample_rate,
                end_seconds=stop / sample_rate, duration_seconds=(stop-first) / sample_rate,
                accepted_findings=accepted, windows=windows,
                temporal=dict(mode='explicit_segment' if explicit else 'fixed_windows',
                              window_seconds=(stop-first) / sample_rate if explicit else WINDOW_SECONDS,
                              count_unit='Analysis windows, not individual sounds or breathing cycles',
                              event_timing_validated=False),
                summary=dict(window_count=len(windows), duration_seconds_by_status=durations),
                warnings=warnings)


def _plain(value):
    return ''.join(character for character in str(value) if character.isprintable())


def format_respiratory_summary(record):
    """Plain report of accepted binary findings; never turn margins into confidence."""
    seconds = lambda value: f'{float(value):.2f}'.rstrip('0').rstrip('.')
    windows = record['windows']
    names = [DISPLAY[label] for label in record['accepted_findings']]
    research_message = (record.get('research_status') or {}).get('message')
    research_notes = [_plain(research_message)] if research_message else []
    disabled_notes = [target.capitalize() + " positive detection is disabled by this model's validation policy."
                      for target in ('crackle', 'wheeze')
                      if record.get('positive_detection_enabled', {}).get(target) is False]
    if names:
        conclusion = 'Detected: ' + ', '.join(names)
        if len(names) == 2 and not any(w.get('label') == 'both' for w in windows):
            conclusion += ' (in separate analysis regions)'
    else:
        conclusion = {'quiet': 'Near digital silence; no sound classification was attempted.',
                      'no_wheeze_crackle_detected': 'No wheeze or crackles accepted in the analyzed regions.',
                      'uncertain': 'Uncertain; no wheeze or crackle finding accepted.',
                      'invalid_audio': 'Audio unavailable or invalid; see the region results.'}[record['status']]
    lines = ['', 'CLINICAL EARS - RESPIRATORY SUMMARY', '=' * 52,
             'File: ' + _plain(Path(record['source']).name),
             'Model: ' + _plain(record['model_id']),
             'Analyzed: ' + seconds(record['start_seconds']) + '–' + seconds(record['end_seconds']) + ' s',
             *research_notes, *disabled_notes, 'Result: ' + conclusion, '', 'Analysis regions:']
    for window in windows[:24]:
        finding_text = []
        for target in ('crackle', 'wheeze'):
            finding = window.get('findings', {}).get(target)
            if finding:
                finding_text.append(DISPLAY[target] + ': ' + {'present': 'detected', 'absent': 'not detected',
                                                              'uncertain': 'uncertain'}[finding['state']]
                                    + (' (positive detection disabled)'
                                       if record.get('positive_detection_enabled', {}).get(target) is False else ''))
        description = '; '.join(finding_text) if finding_text else {
            'quiet': 'Near digital silence', 'invalid_audio': 'Invalid audio', 'uncertain': 'Uncertain'}[window['status']]
        lines.append(f"  {seconds(window['start_seconds'])}–{seconds(window['end_seconds'])} s: {description}")
    if len(windows) > 24:
        lines.append(f'  ... {len(windows)-24} more regions in the JSON above.')
    lines += ['', 'Time breakdown (adjacent regions, without double-counting):']
    for state, label in [('target_detected', 'Accepted findings'),
                         ('no_wheeze_crackle_detected', 'No wheeze or crackles detected'),
                         ('quiet', 'Near digital silence'), ('uncertain', 'Uncertain with no accepted finding'),
                         ('invalid_audio', 'Invalid/unavailable')]:
        lines.append(f"  {label}: {seconds(record['summary']['duration_seconds_by_status'][state])} s")
    lines += ['', 'Regions are analysis windows, not counts of breaths or individual crackles.',
              'A negative finding does not mean healthy or ordinary room background.',
              *[_plain(warning) for warning in record['warnings'] if warning not in disabled_notes and warning != research_message]]
    return '\n'.join(lines) + '\n'
