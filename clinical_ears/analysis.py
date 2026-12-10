"""Bounded file analysis with explicit audio states and exploratory bout timing."""
import json
from pathlib import Path
import numpy as np
from clinical_ears.core import inspect_audio, result
from clinical_ears.episodes import summarize_events
from clinical_ears.selection import ROOT

CELL_SECONDS = 1.0
CONTEXT_SECONDS = 3.0
MAX_SECONDS = 300


def audio_state(decision):
    if decision.get('status') == 'stream_unavailable':
        return 'unavailable'
    if decision.get('reason') == 'silence':
        return 'quiet'
    if decision.get('reason') == 'trained_background_class':
        return 'background'
    if decision.get('status') == 'target_detected':
        return 'target_activity'
    return 'uncertain'


def capabilities(model_classes, root=ROOT):
    path = Path(root) / 'models/capabilities.json'
    entries = json.loads(path.read_text()).get('capabilities', []) if path.exists() else []
    entries = [dict(entry) for entry in entries]
    for entry in entries:
        if entry.get('class_name') and entry['class_name'] not in model_classes:
            entry.update(status='not_in_selected_model', method='Unavailable with this selected model')
    return entries


def analyze_file(args):
    import soundfile as sf
    from clinical_ears.runtime import settings, classify
    from clinical_ears.resources import guard
    backend, config = settings(args)
    with sf.SoundFile(args.audio) as source:
        sr, frames = source.samplerate, len(source)
        duration = frames / sr
        if source.channels not in (1, 2) or not 0 < duration <= MAX_SECONDS:
            raise ValueError('Analysis requires mono/stereo audio between 0 and 300 seconds')
        windows = []
        cell_samples = round(CELL_SECONDS * sr)
        half_context = round((CONTEXT_SECONDS - CELL_SECONDS) / 2 * sr)
        for start in range(0, frames, cell_samples):
            if getattr(args, 'guard_resources', False):
                guard(getattr(args, 'activity_monitor', False))
            end = min(start + cell_samples, frames)
            source.seek(start)
            raw = source.read(end-start, dtype='float32', always_2d=True)
            # Check each original channel before downmix; antiphase stereo is
            # ambiguous, not evidence that the room is quiet.
            channel_checks = [inspect_audio(raw[:, c], sr, config=config) for c in range(raw.shape[1])]
            bad = next((v for v in channel_checks if v and v['status'] == 'stream_unavailable'), None)
            quiet = all(v and v['reason'] == 'silence' for v in channel_checks)
            context_start, context_end = max(0, start-half_context), min(frames, end+half_context)
            if bad:
                decision = bad
            elif quiet:
                decision = result('no_target_detected', 'silence')
            else:
                source.seek(context_start)
                context = source.read(context_end-context_start, dtype='float32', always_2d=True)
                if (raw.shape[1] == 2 and inspect_audio(raw.mean(axis=1), sr, config=config)):
                    decision = result('uncertain', 'stereo_cancellation_or_invalid_downmix')
                else:
                    decision = classify(context.mean(axis=1), sr, backend, config)
                    if decision.get('reason') == 'silence':
                        decision = result('uncertain', 'active_cell_with_quiet_context')
            windows.append(dict(start_seconds=start/sr, end_seconds=end/sr,
                                context_start_seconds=context_start/sr, context_end_seconds=context_end/sr,
                                audio_state=audio_state(decision), experimental=True, **decision))
    events, episodes = summarize_events(windows)
    context_scores = {}
    for window in windows:
        for label, score in window.get('pretrained_context_scores', {}).items():
            context_scores[label] = max(context_scores.get(label, 0), score)
    totals = {key: 0.0 for key in ('quiet', 'background', 'uncertain', 'unavailable', 'target_activity')}
    for window in windows:
        totals[window['audio_state']] += window['end_seconds'] - window['start_seconds']
    help_calls, speech = [], dict(status='disabled', method='Local Vosk English request candidates')
    if not getattr(args, 'no_speech', False):
        from clinical_ears.speech import analyze_requests
        excluded = [(w['start_seconds'], w['end_seconds']) for w in windows
                    if w['audio_state']=='unavailable' or w.get('reason')=='stereo_cancellation_or_invalid_downmix']
        help_calls, speech = analyze_requests(args.audio, activity_monitor=getattr(args, 'activity_monitor', False),
                                             enabled_guard=getattr(args, 'guard_resources', False), excluded_intervals=excluded)
    if events or help_calls:
        top = max(events, key=lambda e: e['score']) if events else None
        overall = dict(status='target_detected', reason='experimental_timeline_candidates',
                       label=top['label'] if top else 'Assistance_request',
                       score=top['score'] if top else max(c['score'] for c in help_calls),
                       scores={}, probability_calibrated=False)
    elif totals['unavailable']:
        overall = result('stream_unavailable', 'invalid_audio_segments')
    elif totals['uncertain']:
        overall = result('uncertain', 'unresolved_audio_segments')
    elif totals['background']:
        overall = result('no_target_detected', 'trained_background_class')
    else:
        overall = result('no_target_detected', 'silence')
    warnings = []
    if totals['unavailable']:
        warnings.append('Some audio is invalid or unavailable. Results cover valid regions only; missing regions are not quiet.')
    return dict(**overall, analysis_version=2, model_id=backend.model_dir.name,
                quality='partial_invalid' if totals['unavailable'] else 'valid', warnings=warnings,
                source=str(Path(args.audio).resolve()), duration_seconds=round(duration, 3),
                start_seconds=0.0, end_seconds=duration, audio_state=audio_state(overall),
                events=events, episodes=episodes, windows=windows, help_calls=help_calls, speech=speech,
                pretrained_context_scores=context_scores,
                capabilities=capabilities(backend.metadata.get('classes', [])),
                summary=dict(event_count=len(events), repeated_episode_count=sum(e['kind']=='repeated' for e in episodes),
                             sustained_episode_count=sum(e['kind']=='sustained' for e in episodes), help_call_count=len(help_calls),
                             **{key+'_seconds':round(value, 3) for key,value in totals.items()}),
                temporal=dict(status='experimental', resolution_seconds=CELL_SECONDS, context_seconds=CONTEXT_SECONDS,
                              repeat_gap_seconds=10, sustained_seconds=4,
                              count_unit='Separated acoustic bouts; not individual coughs',
                              limitation='Clip-trained model; timing and clinical severity are not validated.'))
