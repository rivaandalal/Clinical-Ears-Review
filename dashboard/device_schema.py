"""Explicit metadata-only schema for supervised ambient device validation."""
import re
from dashboard.events import number

EXPERTS = ('nonverbal-v1', 'vocal-expanded-v1', 'heavy-breathing-v1', 'candidate')
ID = re.compile(r'[A-Za-z0-9_-]{1,128}')
SHA = re.compile(r'[a-f0-9]{64}')
CLASSES = frozenset(('Coughing_Audios', 'Sneezing_Audios', 'Throat_Clearing_Audios',
    'Crying_Audios', 'Screaming_Audios', 'Snoring_Audios', 'Moaning_Audios', 'Gasp_Audios', 'Panting_Audios'))


def score_map(values, keys):
    return {k: float(v) for k, v in values.items() if k in keys and number(v, 1)} if isinstance(values, dict) else {}


def device_details(record):
    clean = {}
    for field, keys in (('class_cutoffs', CLASSES), ('background_cutoffs', EXPERTS)):
        if isinstance(record.get(field), dict):
            clean[field] = score_map(record[field], keys)
    if record.get('detail_method') == 'native_1s_same_model_v1' and record.get('detail_resolution_seconds') == 1:
        clean.update(detail_method=record['detail_method'], detail_resolution_seconds=1)
        cells = record.get('timeline')
        if isinstance(cells, list) and len(cells) == 10:
            rows = []
            for i, cell in enumerate(cells):
                if (not isinstance(cell, dict) or cell.get('start_seconds') != i or cell.get('end_seconds') != i+1
                    or cell.get('status') not in {'target_detected', 'no_target_detected', 'uncertain', 'stream_unavailable'}
                    or not isinstance(cell.get('reason'), str) or not ID.fullmatch(cell['reason'])):
                    break
                row = dict(start_seconds=i, end_seconds=i+1, status=cell['status'], reason=cell['reason'],
                           scores=score_map(cell.get('scores'), CLASSES),
                           background_scores=score_map(cell.get('background_scores'), EXPERTS),
                           accepted_labels=list(dict.fromkeys(v for v in (cell.get('accepted_labels') if isinstance(cell.get('accepted_labels'), list) else []) if isinstance(v, str) and v in CLASSES)),
                           background_accepted=list(dict.fromkeys(v for v in (cell.get('background_accepted') if isinstance(cell.get('background_accepted'), list) else []) if isinstance(v, str) and v in EXPERTS)),
                           coverage_complete=cell.get('coverage_complete') is True)
                from datetime import datetime, timezone
                for key in ('host_receive_start', 'host_receive_end'):
                    try:
                        value = datetime.fromisoformat(cell[key].replace('Z', '+00:00'))
                        if value.tzinfo: row[key] = value.astimezone(timezone.utc).isoformat()
                    except (KeyError, TypeError, AttributeError, ValueError):
                        pass
                rows.append(row)
            if len(rows) == 10:
                clean['timeline'] = rows
    for key in ('session_id', 'segment_id', 'record_kind', 'timing_basis', 'transport', 'firmware_id', 'usb_stream_id', 'decision_policy_id', 'classification_mode', 'display_label', 'display_model_id', 'display_reason'):
        value = record.get(key)
        if isinstance(value, str) and ID.fullmatch(value):
            clean[key] = value
    for key in ('host_receive_start', 'host_receive_end', 'gap_start', 'gap_end'):
        value = record.get(key)
        if isinstance(value, str):
            from datetime import datetime, timezone
            try:
                parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
                if parsed.tzinfo is not None:
                    clean[key] = parsed.astimezone(timezone.utc).isoformat()
            except ValueError:
                pass
    for key in ('window_index', 'segment_offset_start', 'segment_offset_end',
                'inference_seconds', 'queue_delay_seconds', 'window_seconds', 'hop_seconds',
                'receive_gap_seconds', 'unprocessed_seconds', 'sample_rate', 'channels', 'sample_width', 'device_sample_start', 'device_sample_end',
                'device_sequence_start', 'device_sequence_end', 'firmware_queue_drops', 'firmware_dma_overruns', 'transport_corruptions'):
        if number(record.get(key), 1e12):
            clean[key] = record[key]
    for key in ('coverage_complete', 'multiple_candidates', 'continuity_verified', 'transport_continuity_verified'):
        if isinstance(record.get(key), bool):
            clean[key] = record[key]
    if number(record.get('display_score'), 1):
        clean['display_score'] = record['display_score']
    if number(record.get('class_threshold_override'), 1):
        clean['class_threshold_override'] = record['class_threshold_override']
    if isinstance(record.get('bundle_sha256'), str) and SHA.fullmatch(record['bundle_sha256']):
        clean['bundle_sha256'] = record['bundle_sha256']
    if isinstance(record.get('model_checksums'), dict):
        clean['model_checksums'] = {k: v for k, v in record['model_checksums'].items()
                                    if isinstance(k, str) and ID.fullmatch(k) and isinstance(v, str) and SHA.fullmatch(v)}
    if isinstance(record.get('detections'), list):
        clean['detections'] = []
        for row in record['detections'][:12]:
            if not isinstance(row, dict) or row.get('model_id') not in EXPERTS:
                continue
            if not isinstance(row.get('label'), str) or not ID.fullmatch(row['label']):
                continue
            item = dict(label=row['label'], model_id=row['model_id'], probability_calibrated=False)
            for key in ('score', 'margin'):
                if number(row.get(key), 1):
                    item[key] = row[key]
            clean['detections'].append(item)
    if isinstance(record.get('specialist_results'), list):
        clean['specialist_results'] = []
        for row in record['specialist_results'][:3]:
            if not isinstance(row, dict) or row.get('model_id') not in EXPERTS:
                continue
            item = dict(model_id=row['model_id'], probability_calibrated=False, scores={})
            for key in ('status', 'reason', 'label', 'candidate'):
                value = row.get(key)
                if isinstance(value, str) and ID.fullmatch(value):
                    item[key] = value
            for key in ('score', 'margin'):
                if number(row.get(key), 1):
                    item[key] = row[key]
            if isinstance(row.get('max_frame_dbfs'), (int, float)) and -120 <= row['max_frame_dbfs'] <= 0:
                item['max_frame_dbfs'] = row['max_frame_dbfs']
            if isinstance(row.get('scores'), dict):
                item['scores'] = {k: v for k, v in list(row['scores'].items())[:32]
                                  if isinstance(k, str) and ID.fullmatch(k) and number(v, 1)}
            clean['specialist_results'].append(item)
    if isinstance(record.get('observation_coverage'), list):
        clean['observation_coverage'] = []
        for row in record['observation_coverage'][:2]:
            if (isinstance(row, dict) and number(row.get('start_seconds'), 1e12)
                    and number(row.get('end_seconds'), 1e12) and row['end_seconds'] >= row['start_seconds']):
                clean['observation_coverage'].append({k: row[k] for k in ('start_seconds', 'end_seconds')})
    duration = record.get('display_duration')
    if (isinstance(duration, dict)
            and duration.get('label') in {'Coughing_Audios', 'Sneezing_Audios'}
            and duration.get('label') == record.get('display_label')
            and duration.get('method') == 'native_1s_blocks_v1'
            and type(duration.get('resolution_seconds')) is int and duration['resolution_seconds'] == 1
            and duration.get('status') in {'estimated', 'not_localized', 'unavailable'}):
        item = {key: duration[key] for key in ('label', 'method', 'resolution_seconds', 'status')}
        seconds = duration.get('seconds')
        if duration['status'] == 'estimated':
            if type(seconds) is int and 1 <= seconds <= 10:
                item['seconds'] = seconds
                clean['display_duration'] = item
        else:
            clean['display_duration'] = item
    return clean
