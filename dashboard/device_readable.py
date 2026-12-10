"""Plain-language Firebase annotations derived only from validated test metadata."""
from datetime import datetime
from zoneinfo import ZoneInfo

from dashboard.monitor_records import normalize_event, number

SUMMARY_KEY = 'Readable_summary'
DEVICE_PATH = 'clinical_ears_v2/device_validation'
NAMES = {
    'Coughing_Audios': 'Cough', 'Sneezing_Audios': 'Sneeze',
    'Throat_Clearing_Audios': 'Throat clearing', 'Crying_Audios': 'Cry',
    'Screaming_Audios': 'Scream', 'Snoring_Audios': 'Snore',
    'Moaning_Audios': 'Moan', 'Gasp_Audios': 'Gasp',
    'Panting_Audios': 'Heavy breathing / panting', 'background': 'Background',
    'uncertain': 'Uncertain', 'unavailable': 'Audio unavailable',
}
STATES = {
    'target_detected': 'Sound detected', 'no_target_detected': 'No target sound detected',
    'uncertain': 'Uncertain classification', 'stream_unavailable': 'Audio unavailable',
    'stream_connected': 'Microphone connected', 'monitoring_stopped': 'Monitoring stopped',
    'resource_stop': 'Stopped to protect computer resources',
}
EXPLANATIONS = {
    'highest_accepted_target': 'The displayed sound has the highest score among accepted target sounds.',
    'quiet_audio': 'The audio was below the quiet-signal cutoff.',
    'silence': 'The audio was below the quiet-signal cutoff.',
    'all_experts_background': 'All three sound classifiers accepted background.',
    'trained_background_class': 'The classifier accepted background.',
    'no_accepted_class': 'No sound class passed all decision checks.',
    'experts_uncertain_or_disagree': 'The classifiers did not produce a clear accepted result.',
    'multiple_expert_candidates': 'More than one specialist accepted a sound; candidates are listed below.',
    'assigned_expert_accepted': 'The specialist assigned to this sound accepted it.',
    'device_disconnected_or_unreachable': 'The microphone could not be reached; this is not observed background audio.',
    'host_receive_gap': 'Audio packets stopped arriving briefly; the partial clip was discarded.',
    'segment_ended_before_full_window': 'The connection ended before a complete audio clip was available.',
    'inference_backlog_window_dropped': 'Processing fell behind and this audio clip was not classified.',
    'stopped_with_unprocessed_windows': 'Monitoring stopped with audio clips still waiting to be processed.',
    'unexpected_packet_format': 'The received audio packet format did not match the verified microphone format.',
    'websocket_connected': 'The microphone connected over Wi-Fi.',
    'usb_connected': 'The microphone audio connection was established over USB.',
    'user_or_resource_stop': 'The monitoring session was stopped.',
    'memory_pressure_warning': 'Monitoring stopped because macOS reported elevated memory pressure.',
    'memory_pressure_critical': 'Monitoring stopped because macOS reported critical memory pressure.',
    'memory_pressure_unknown': 'Monitoring stopped because memory pressure could not be verified.',
}


def readable_summary(record):
    """Do not trust caller-supplied prose, summaries, transcripts, or paths."""
    event = normalize_event(record)
    status = event['status']
    is_clip = event.get('record_kind') == 'window'
    label = event.get('display_label') or event.get('label')
    candidates = event.get('detections', [])
    if not is_clip:
        sound = 'Not applicable - device status record'
    elif label in NAMES:
        sound = NAMES[label]
    elif status == 'target_detected' and candidates:
        sound = ', '.join(dict.fromkeys(NAMES.get(c['label'], 'Other target sound') for c in candidates))
    elif status == 'no_target_detected':
        sound = 'Background' if event['reason'] in {'silence', 'all_experts_background', 'trained_background_class'} else 'No target sound'
    else:
        sound = STATES[status]
    stamp = event.get('host_receive_end') if is_clip else None
    when = datetime.fromisoformat((stamp or event['timestamp']).replace('Z', '+00:00')).astimezone(ZoneInfo('Asia/Kolkata'))
    score = event.get('display_score', event.get('score'))
    reason = event.get('display_reason', event['reason'])
    result = {
        'Record_type': 'Audio classification' if is_clip else 'Device status / connection event',
        'Sound': sound,
        'Time_in_India': when.strftime('%d %b %Y, %I:%M:%S %p IST (UTC+05:30)'),
        'Time_basis': 'Mac audio-receive time; microphone clock is not synchronized' if stamp else 'Time this record was created on the Mac',
        'Status': STATES[status],
        'Confidence_score': f'{score:.3f} / 1.000' if is_clip and number(score, 1) else 'Not available',
        'Score_meaning': 'Raw model score, not a calibrated probability or measured accuracy',
        'Explanation': EXPLANATIONS.get(reason, STATES[status] + '; see the technical reason code for details.'),
        'Model': ('Restored augmented combined model — weighted-F1 7:3' if event['model_id']=='combined-augmented-weighted-7-3-v1' else 'V2 combined ambient sound model' if event['model_id']=='combined-v1' else 'See technical model_id'),
        'Device': event['device_id'],
        'Technical_fields': 'Other fields preserve exact scores, UTC times, event IDs, model checksums and verification metadata.',
    }
    threshold = event.get('class_threshold_override')
    result['Class_threshold'] = f'{threshold:.3f}' if number(threshold, 1) else ('Saved weighted-F1 7:3 per-class thresholds' if event['model_id']=='combined-augmented-weighted-7-3-v1' else 'Original saved per-class thresholds')
    if is_clip:
        width = event.get('window_seconds')
        result['Audio_clip_length'] = f'{width:g} seconds' if number(width) else 'Not recorded'
        duration = event.get('display_duration', {})
        if duration.get('status') == 'estimated':
            result['Estimated_sound_duration'] = f"About {duration['seconds']} seconds of activity in this clip (1-second blocks; not individual event timing)"
        elif duration:
            result['Estimated_sound_duration'] = 'Timing could not be resolved'
        else:
            result['Estimated_sound_duration'] = 'Not measured in this record'
        if not event.get('display_label') and candidates:
            result['Accepted_sounds'] = {
                NAMES.get(c['label'], 'Other target sound'): f"{c['score']:.3f} / 1.000"
                for c in candidates if number(c.get('score'), 1)
            }
    return result


def summary_updates(records):
    """Build bounded additive updates; never replace existing annotations or data."""
    import re
    from dashboard.monitor_cloud import _decode_event, _event_key
    if not isinstance(records, dict) or len(records) > 100:
        raise ValueError('Readable backfill requires at most 100 records per batch')
    updates = {}
    for key, raw in records.items():
        if not isinstance(key, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,160}', key) or not isinstance(raw, dict):
            raise ValueError('Invalid existing event')
        event = normalize_event(_decode_event(raw, key))
        if _event_key(event) != key or event.get('record_kind') not in {'window', 'gap', 'lifecycle'}:
            raise ValueError('Backfill accepts only the existing V2 device events')
        summary = readable_summary(event)
        if SUMMARY_KEY in raw:
            if raw[SUMMARY_KEY] != summary:
                raise ValueError('An existing readable annotation differs; preserved without overwrite')
        else:
            updates[f'{key}/{SUMMARY_KEY}'] = summary
    return updates
