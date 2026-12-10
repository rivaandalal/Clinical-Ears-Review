"""Readable CLI summaries of existing decisions; no extra classification rules."""
import math
from pathlib import Path


LABELS = {
    'Coughing_Audios': 'Coughing',
    'Sneezing_Audios': 'Sneezing',
    'Throat_Clearing_Audios': 'Throat clearing',
    'Moaning_Audios': 'Moaning',
    'Panting_Audios': 'Panting',
    'Screaming_Audios': 'Screaming',
    'Crying_Audios': 'Crying',
    'Gasp_Audios': 'Gasping',
    'Snoring_Audios': 'Snoring',
    'background': 'Background',
}


def should_show_summary(args, stdout):
    """Captured stdout stays JSON-only unless the caller explicitly opts in."""
    if getattr(args, 'json_only', False):
        return False
    return bool(getattr(args, 'summary', False) or stdout.isatty())


def _text(value):
    # Filenames and request phrases must not introduce terminal controls.
    return ''.join(c if c.isprintable() else ' ' for c in str(value))


def _label(value):
    return LABELS.get(value, _text(value).replace('_', ' '))


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 'not reported'
    if not math.isfinite(value) or value < 0:
        return 'not reported'
    return f'{value:.2f}'.rstrip('0').rstrip('.')


def _seconds(value):
    formatted = _number(value)
    return formatted if formatted == 'not reported' else formatted + ' s'


def _interval(event):
    return f"{_seconds(event.get('start_seconds'))} - {_seconds(event.get('end_seconds'))}"


def format_analysis_summary(record):
    """Describe accepted evidence, keeping uncertainty and missing audio explicit."""
    events = record.get('events', [])
    calls = record.get('help_calls', [])
    episodes = record.get('episodes', [])
    summary = record.get('summary', {})
    speech = record.get('speech', {})
    labels = list(dict.fromkeys(_label(e['label']) for e in events))
    if calls:
        labels.append('Help request')
    if labels:
        conclusion = 'Detected: ' + ', '.join(labels)
    elif record.get('status') == 'stream_unavailable':
        conclusion = 'Unavailable: some or all audio could not be analyzed reliably.'
    elif record.get('status') == 'uncertain':
        conclusion = 'Uncertain: no target sound was accepted.'
    elif record.get('reason') == 'silence':
        conclusion = 'Quiet / no sound above the silence cutoff.'
    elif record.get('reason') == 'trained_background_class':
        conclusion = 'Background sound; no target sound accepted.'
    else:
        conclusion = 'No target sound accepted.'

    lines = [
        '', 'CLINICAL EARS - READABLE SUMMARY', '=' * 52,
        'File: ' + _text(Path(record['source']).name if record.get('source') else 'not reported'),
        'Model: ' + _text(record.get('model_id', 'not reported')),
        'Length: ' + _seconds(record.get('duration_seconds')),
        'Result: ' + conclusion,
        '', f'Detected sound regions: {len(events)}',
    ]
    for event in events[:12]:
        lines.append(f"  {_interval(event):25} {_label(event['label'])}")
    if len(events) > 12:
        lines.append(f'  ... {len(events) - 12} more regions in the full JSON above.')
    lines.extend(['', 'Time breakdown:'])
    for field, label in [('target_activity_seconds', 'Detected sounds'),
                         ('background_seconds', 'Background'), ('quiet_seconds', 'Quiet'),
                         ('uncertain_seconds', 'Uncertain'), ('unavailable_seconds', 'Unavailable')]:
        lines.append(f"  {label + ':':18} {_seconds(summary.get(field))}")
    lines.extend(['', 'Cough/sneeze groups: '
                  f"{sum(e.get('kind') == 'repeated' for e in episodes)} repeated; "
                  f"{sum(e.get('kind') == 'sustained' for e in episodes)} sustained."])
    groups = [e for e in episodes if e.get('kind') in ('repeated', 'sustained')]
    for episode in groups[:8]:
        lines.append(f"  {_interval(episode)}: {_label(episode['label'])}, {episode['kind']} "
                     f"({_number(episode.get('event_count'))} acoustic regions)")
    if len(groups) > 8:
        lines.append(f'  ... {len(groups) - 8} more groups in the full JSON above.')
    speech_status = speech.get('status')
    if calls:
        lines.append(f'Help requests: {len(calls)} experimental match(es).')
        for call in calls[:8]:
            lines.append(f"  {_interval(call)}: \"{_text(call.get('phrase', 'not reported'))}\"")
        if len(calls) > 8:
            lines.append(f'  ... {len(calls) - 8} more matches in the full JSON above.')
    elif speech_status == 'disabled':
        lines.append('Help requests: not checked (speech detection disabled).')
    elif speech_status == 'unavailable':
        lines.append('Help requests: not checked (speech detector unavailable).')
    elif speech_status == 'experimental':
        lines.append('Help requests: none accepted.')
    else:
        lines.append('Help requests: check not confirmed (speech status not reported or incomplete).')
    if record.get('quality') == 'partial_invalid':
        lines.append('Audio quality: partial invalid audio; unavailable sections are not quiet.')
    for warning in record.get('warnings', []):
        lines.append('Warning: ' + _text(warning))
    lines.extend(['', 'Region times are approximate; regions are not exact individual sound counts.',
                  'Candidate scores and pretrained indicators above are not accepted detections.'])
    return '\n'.join(lines)
