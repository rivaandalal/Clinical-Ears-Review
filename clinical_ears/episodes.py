"""Experimental acoustic bouts, not individual physiological cough counts.

Windows must partition the recording. Adjacent detections of the same label
form one bout. Repeated means at least two separated bouts within ten seconds;
sustained means one bout lasting at least four seconds. These are explicit
engineering definitions, not a diagnosis of normality, severity or duration.
"""
import math

REPEAT_GAP_SECONDS = 10.0
SUSTAINED_SECONDS = 4.0
EPISODE_LABELS = {'Coughing_Audios', 'Sneezing_Audios'}


def summarize_events(windows):
    events = []
    last_end = 0.0
    contiguous = False
    epoch = 0
    for window in windows:
        start, end = float(window['start_seconds']), float(window['end_seconds'])
        if not all(math.isfinite(v) for v in (start, end)) or start < last_end - 1e-6 or end <= start:
            raise ValueError('Episode windows must be ordered, finite and nonoverlapping')
        if start > last_end + 1e-6 or window.get('status') == 'stream_unavailable':
            epoch += 1
            contiguous = False
        last_end = end
        label = window.get('label')
        if window.get('status') != 'target_detected' or not label:
            contiguous = False
            continue
        score = float(window.get('score', 0))
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Event score must be finite and in [0,1]')
        if contiguous and events[-1]['label'] == label:
            events[-1]['end_seconds'] = end
            events[-1]['score'] = max(events[-1]['score'], score)
        else:
            events.append(dict(label=label, start_seconds=start, end_seconds=end,
                               score=score, source='acoustic_window_bout',
                               experimental=True, epoch=epoch))
        contiguous = True
    episodes = []
    for label in sorted(EPISODE_LABELS):
        for event in [e for e in events if e['label'] == label]:
            previous = episodes[-1] if episodes else None
            proven_gap = previous and any(
                w.get('status')=='no_target_detected'
                and w['start_seconds']>=previous['end_seconds']-1e-6
                and w['end_seconds']<=event['start_seconds']+1e-6 for w in windows)
            if (previous and previous['label'] == label and previous['epoch'] == event['epoch']
                    and proven_gap
                    and event['start_seconds'] - previous['end_seconds'] <= REPEAT_GAP_SECONDS):
                previous['end_seconds'] = event['end_seconds']
                previous['event_count'] += 1
                previous['active_seconds'] += event['end_seconds'] - event['start_seconds']
                previous['kind'] = 'repeated'
            else:
                duration = event['end_seconds'] - event['start_seconds']
                episodes.append(dict(label=label, start_seconds=event['start_seconds'],
                                     end_seconds=event['end_seconds'], event_count=1,
                                     active_seconds=duration, epoch=event['epoch'],
                                     kind='sustained' if duration >= SUSTAINED_SECONDS else 'isolated',
                                     experimental=True))
    for episode in episodes:
        episode['duration_seconds'] = round(episode['end_seconds'] - episode['start_seconds'], 3)
        episode.pop('epoch')
    for event in events:
        event.pop('epoch')
    return events, sorted(episodes, key=lambda e: e['start_seconds'])
