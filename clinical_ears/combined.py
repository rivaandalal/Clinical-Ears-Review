"""One interface to pinned specialists, sharing a frozen YAMNet encoder.

Every routed label retains its expert's complete original decision rule.
Scores from different experts are neither averaged nor ranked against each other.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from clinical_ears.artifacts import sha256_file, sha256_directory
from clinical_ears.backends import YamnetBackend, verify_artifacts, tensorflow
from clinical_ears.core import DecisionConfig, decide_scores, inspect_audio, result
from clinical_ears.event_features import prepare_event_audio, pool_event_embeddings
from clinical_ears.selection import ROOT

DEFAULT_BUNDLE = ROOT / 'models/combined-v1'
MAX_SECONDS = 300


def _model_directory(spec, root):
    name = spec.get('directory')
    if not isinstance(name, str) or Path(name).is_absolute() or '..' in Path(name).parts:
        raise ValueError('Combined expert directory must be inside models/')
    directory = (root / name).resolve()
    if not directory.is_relative_to((root / 'models').resolve()):
        raise ValueError('Combined expert escaped models/')
    if sha256_file(directory / 'metadata.json') != spec.get('metadata_sha256'):
        raise ValueError('Combined expert metadata changed: ' + name)
    return directory


def read_bundle(bundle_dir=DEFAULT_BUNDLE, root=ROOT):
    root, bundle_dir = Path(root).resolve(), Path(bundle_dir).resolve()
    if not bundle_dir.is_relative_to(root / 'models'):
        raise ValueError('Combined bundle must be inside models/')
    bundle = json.loads((bundle_dir / 'ensemble.json').read_text())
    if (bundle.get('schema_version') != 1 or bundle.get('recording_domain') != 'ambient'
            or bundle.get('status') != 'experimental_opt_in'
            or bundle.get('window_seconds') != 10 or bundle.get('hop_seconds') != 2):
        raise ValueError('Unsupported combined bundle contract')
    experts, routes = bundle.get('experts'), bundle.get('routes')
    if not isinstance(experts, dict) or not 1 <= len(experts) <= 4 or not isinstance(routes, dict) or not routes:
        raise ValueError('Combined bundle needs bounded experts and routes')
    contracts = []
    for name, spec in experts.items():
        if not isinstance(name, str) or not isinstance(spec, dict):
            raise ValueError('Invalid combined expert')
        directory = _model_directory(spec, root)
        # Constructor validates the same feature contract as ordinary prediction.
        meta = YamnetBackend(directory).metadata
        verify_artifacts(directory, meta)
        from clinical_ears.policy import prediction_arguments
        prediction_arguments(Path('unused.wav'), directory, root / '.cache/yamnet')
        classes = meta['classes']
        if (not isinstance(classes, list) or len(classes) != len(set(classes))
                or np.load(directory / meta['labels_file'], allow_pickle=False).tolist() != classes):
            raise ValueError('Combined saved labels do not match metadata')
        minimum = meta.get('minimum_audio_seconds', .975)
        if not isinstance(minimum, (int, float)) or not np.isfinite(minimum) or not .25 <= minimum <= .975:
            raise ValueError('Unsupported expert minimum duration')
        policy = json.loads((directory / 'decision_policy.json').read_text())
        DecisionConfig(policy['silence_dbfs'], .65, policy['margin'], policy['thresholds'])
        if set(policy['thresholds']) != set(classes):
            raise ValueError('Combined policy must include every original class')
        contracts.append((meta['backbone_sha256'], policy['silence_dbfs']))
        assigned = [label for label, expert in routes.items() if expert == name]
        if not assigned or any(label not in classes or label == 'background' for label in assigned):
            raise ValueError('Combined routes must name learned target classes')
    if any(expert not in experts for expert in routes.values()) or len(set(contracts)) != 1:
        raise ValueError('Combined experts require matching backbone and signal gate')
    if 'auscultation' in bundle:
        _model_directory(bundle['auscultation'], root)
    return bundle


def apply_expert_scores(scores, metadata, configs, duration_seconds, *, sample_count=None, sample_rate=None):
    """Preserve the complete original decision, including non-routed winners."""
    if not np.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError('Combined duration must be finite and positive')
    if (sample_count is None) != (sample_rate is None):
        raise ValueError('Sample count and rate must be provided together')
    if sample_count is not None and (not isinstance(sample_count, (int, np.integer)) or sample_count < 1
            or not isinstance(sample_rate, (int, np.integer)) or sample_rate < 1):
        raise ValueError('Sample count and rate must be positive integers')
    decisions = {}
    for name, meta in metadata.items():
        minimum = meta.get('minimum_audio_seconds', .975)
        too_short = (sample_count < int(sample_rate * minimum) if sample_count is not None
                     else duration_seconds < minimum)
        if too_short:
            decisions[name] = result('uncertain', 'audio_too_short_for_model')
        else:
            decisions[name] = decide_scores(scores[name], meta['classes'], configs[name])
    return decisions


def combine_decisions(decisions, routes):
    """Keep every nominated expert decision; do not force a single winner."""
    if not decisions or any(expert not in decisions for expert in routes.values()):
        raise ValueError('Combined decision is missing an assigned expert')
    detections = []
    for label, expert in routes.items():
        decision = decisions[expert]
        if decision.get('status') == 'target_detected' and decision.get('label') == label:
            detections.append({'label': label, 'model_id': expert,
                               'score': decision.get('score'), 'margin': decision.get('margin'),
                               'probability_calibrated': False})
    unavailable = any(d.get('status') == 'stream_unavailable' for d in decisions.values())
    if detections:
        state = result('target_detected', 'multiple_expert_candidates' if len(detections) > 1 else 'assigned_expert_accepted')
        state['label'] = detections[0]['label'] if len(detections) == 1 else None
    elif unavailable:
        state = result('stream_unavailable', 'expert_unavailable')
    elif all(d.get('reason') == 'silence' for d in decisions.values()):
        state = result('no_target_detected', 'silence')
    elif all(d.get('reason') == 'trained_background_class' for d in decisions.values()):
        state = result('no_target_detected', 'all_experts_background')
    else:
        state = result('uncertain', 'experts_uncertain_or_disagree')
    return dict(state, detections=detections, multiple_candidates=len(detections) > 1,
                coverage_complete=not unavailable, experts=decisions)


class CombinedBackend:
    def __init__(self, bundle_dir=DEFAULT_BUNDLE, yamnet_dir=None, root=ROOT):
        self.root = Path(root).resolve()
        self.model_dir = Path(bundle_dir).resolve()
        self.bundle = read_bundle(self.model_dir, self.root)
        self.bundle_sha256 = sha256_file(self.model_dir / 'ensemble.json')
        self.expert_specs = self.bundle['experts']
        self.metadata, self.configs = {}, {}
        for name, spec in self.expert_specs.items():
            directory = _model_directory(spec, self.root)
            self.metadata[name] = json.loads((directory / 'metadata.json').read_text())
            policy = json.loads((directory / 'decision_policy.json').read_text())
            self.configs[name] = DecisionConfig(policy['silence_dbfs'], .65, policy['margin'], policy['thresholds'])
        self.yamnet_dir = Path(yamnet_dir or self.root / '.cache/yamnet')
        self.loaded, self.heads = False, {}
        self.encoder_calls = 0

    def load(self):
        if self.loaded:
            return
        from clinical_ears.resources import guard
        guard()
        if sha256_file(self.model_dir / 'ensemble.json') != self.bundle_sha256:
            raise ValueError('Combined route manifest changed during prediction')
        read_bundle(self.model_dir, self.root)
        digest = next(iter(self.metadata.values()))['backbone_sha256']
        if sha256_directory(self.yamnet_dir) != digest:
            raise ValueError('Combined YAMNet backbone checksum mismatch')
        self.tf = tensorflow(1)
        for name, meta in self.metadata.items():
            guard()
            directory = _model_directory(self.expert_specs[name], self.root)
            head = self.tf.keras.models.load_model(directory / meta['model_file'], compile=False)
            if head.input_shape[-1] != meta['embedding_dim'] or head.output_shape[-1] != len(meta['classes']):
                raise ValueError('Combined expert shape does not match labels')
            self.heads[name] = head
        self.encoder = self.tf.saved_model.load(str(self.yamnet_dir))
        guard()
        self.loaded = True

    def score_features(self, feature):
        feature = np.asarray(feature, dtype=np.float32)
        if feature.shape != (2048,) or not np.isfinite(feature).all():
            raise ValueError('Combined features must be one finite 2048-vector')
        self.load()
        return {name: head(feature[None, :], training=False).numpy()[0] for name, head in self.heads.items()}

    def classify_features(self, feature, duration_seconds, *, sample_count=None, sample_rate=None):
        decisions = apply_expert_scores(self.score_features(feature), self.metadata, self.configs, duration_seconds,
                                        sample_count=sample_count, sample_rate=sample_rate)
        return combine_decisions(decisions, self.bundle['routes'])

    def _early(self, decision):
        return combine_decisions({name: dict(decision) for name in self.metadata}, self.bundle['routes'])

    def classify(self, raw, sample_rate):
        raw = np.asarray(raw)
        if raw.ndim == 1:
            raw = raw[:, None]
        if raw.ndim != 2 or raw.shape[1] not in (1, 2):
            return self._early(result('stream_unavailable', 'empty_or_non_mono_audio'))
        config = next(iter(self.configs.values()))
        checks = [inspect_audio(raw[:, i], sample_rate, config=config) for i in range(raw.shape[1])]
        invalid = next((d for d in checks if d and d['status'] == 'stream_unavailable'), None)
        if invalid:
            return self._early(invalid)
        if all(d and d['reason'] == 'silence' for d in checks):
            return self._early(result('no_target_detected', 'silence'))
        mono = raw.mean(axis=1)
        downmix = inspect_audio(mono, sample_rate, config=config)
        if downmix:
            return self._early(result('uncertain', 'stereo_cancellation_or_invalid_downmix'))
        duration = len(mono) / sample_rate
        if duration > 10 + 1 / sample_rate:
            raise ValueError('Combined classification requires native windows of at most 10 seconds')
        if all(len(mono) < int(sample_rate * meta.get('minimum_audio_seconds', .975)) for meta in self.metadata.values()):
            return self._early(result('uncertain', 'audio_too_short_for_model'))
        self.load()
        waveform = prepare_event_audio(mono, sample_rate)
        _, embeddings, _ = self.encoder(self.tf.convert_to_tensor(waveform, dtype=self.tf.float32))
        self.encoder_calls += 1
        return self.classify_features(pool_event_embeddings(embeddings.numpy()), duration,
                                      sample_count=len(mono), sample_rate=sample_rate)


def analyze_combined(args):
    """Bounded file reads using unchanged predict windows, not 3s timeline cells."""
    import soundfile as sf
    from clinical_ears.resources import guard
    guard()
    bundle_dir = getattr(args, 'bundle_dir', None) or DEFAULT_BUNDLE
    if getattr(args, 'recording_type', 'ambient') == 'auscultation':
        from types import SimpleNamespace
        from clinical_ears.respiratory import analyze_respiratory
        bundle = read_bundle(bundle_dir)
        if 'auscultation' not in bundle:
            raise ValueError('Wheeze/crackle are excluded from the active ambient scope. Historical respiratory models remain archived.')
        directory = _model_directory(bundle['auscultation'], ROOT)
        record = analyze_respiratory(SimpleNamespace(audio=args.audio, recording_type='auscultation',
                  model_dir=directory, yamnet_dir=args.yamnet_dir, activity_monitor=False, start=None, end=None))
        record['combined_interface'] = 'combined-v1'
        return record
    backend = CombinedBackend(bundle_dir, args.yamnet_dir)
    windows = []
    with sf.SoundFile(args.audio) as source:
        sr, length = source.samplerate, len(source)
        duration = length / sr
        if source.channels not in (1, 2) or not 4000 <= sr <= 192000 or not 0 < duration <= MAX_SECONDS:
            raise ValueError('Combined input requires mono/stereo audio at 4-192 kHz, between 0 and 300 seconds')
        width, hop = round(10 * sr), round(2 * sr)
        for start in range(0, length, hop):
            guard()
            source.seek(start)
            raw = source.read(width, dtype='float32', always_2d=True)
            decision = backend.classify(raw, sr)
            windows.append(dict(start_seconds=start/sr, end_seconds=(start+len(raw))/sr, **decision))
            if start + width >= length:
                break
    labels = list(dict.fromkeys(d['label'] for window in windows for d in window['detections']))
    unavailable = any(w['status'] == 'stream_unavailable' or not w['coverage_complete'] for w in windows)
    if labels:
        status, reason = 'target_detected', 'assigned_expert_candidates'
    elif unavailable:
        status, reason = 'stream_unavailable', 'invalid_audio_segments'
    elif any(w['status'] == 'uncertain' for w in windows):
        status, reason = 'uncertain', 'unresolved_audio_segments'
    elif any(w['reason'] == 'all_experts_background' for w in windows):
        status, reason = 'no_target_detected', 'all_experts_background'
    else:
        status, reason = 'no_target_detected', 'silence'
    return dict(status=status, reason=reason, label=labels[0] if len(labels) == 1 else None,
                labels=labels, model_id=backend.bundle['model_id'], recording_type='ambient',
                combined_version=1, probability_calibrated=False, scores={},
                source=str(Path(args.audio).resolve()), duration_seconds=duration,
                routes=backend.bundle['routes'], bundle_sha256=backend.bundle_sha256,
                expert_metadata_sha256={k:v['metadata_sha256'] for k,v in backend.expert_specs.items()},
                windows=windows, coverage_complete=not unavailable,
                multiple_candidate_windows=sum(w['multiple_candidates'] for w in windows),
                encoder_calls=backend.encoder_calls, window_seconds=10, hop_seconds=2,
                scope='Experimental specialist combination. Multiple candidates can reflect overlap or disagreement. '
                      'Overall false alarms may increase. No clinical severity or exact episode-count validation.')


def format_combined_summary(record):
    from clinical_ears.console import _label, _text, _seconds
    if record.get('combined_interface') and not record.get('combined_version'):
        from clinical_ears.respiratory import format_respiratory_summary
        return format_respiratory_summary(record)
    def display(label):
        return 'Heavy breathing / panting' if label == 'Panting_Audios' else _label(label)
    labels = record.get('labels', [])
    if labels:
        conclusion = 'Detected candidates: ' + ', '.join(display(label) for label in labels)
    elif record['status'] == 'stream_unavailable':
        conclusion = 'Unavailable: audio could not be analyzed reliably.'
    elif record['status'] == 'uncertain':
        conclusion = 'Uncertain: no target sound accepted.'
    elif record.get('reason') == 'silence':
        conclusion = 'Quiet / no sound above the silence cutoff.'
    else:
        conclusion = 'Background sound; no target sound accepted by the specialists.'
    lines = ['', 'CLINICAL EARS - COMBINED RESULT', '='*52,
             'File: ' + _text(Path(record.get('source', '')).name),
             'Length: ' + _seconds(record.get('duration_seconds')), 'Result: ' + conclusion]
    if record.get('multiple_candidate_windows'):
        lines.append('Several detectors accepted different sounds in the same window; overlap or disagreement is unresolved.')
    if not record.get('coverage_complete', True):
        lines.append('Coverage is incomplete; unavailable audio is not quiet.')
    for label in labels:
        model = record.get('routes', {}).get(label, '')
        lines.append('  ' + display(label) + ' — ' + _text(model))
    windows = [w for w in record.get('windows', []) if w.get('detections')]
    for window in windows[:8]:
        lines.append('  ' + _seconds(window['start_seconds']) + ' - ' + _seconds(window['end_seconds'])
                     + ': ' + ', '.join(display(d['label']) for d in window['detections']))
    if len(windows) > 8:
        lines.append('  More windows are available in the JSON output.')
    lines.extend(['', 'The original expert scores and cutoffs are preserved.',
                  'Overlapping windows are not individual sound counts. Combined precision is not guaranteed.'])
    return '\n'.join(lines)
