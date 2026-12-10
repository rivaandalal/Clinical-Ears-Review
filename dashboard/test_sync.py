"""Publish every complete decision in a selected append-only test log.

Run with python -m dashboard.test_sync. No audio, inference or credentials are
loaded by ingestion. Firebase authentication uses the existing server-side ADC.
"""
import argparse
from dataclasses import replace
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
import time

from dashboard.events import normalize_event
from dashboard.firebase import FirebaseClient, FirebaseConfig, FirebaseError

ROOT = Path(__file__).resolve().parents[1]
MAX_LINE = 8_000_000


def dashboard_record(record, device_id):
    """Adapt combined windows without inventing a winning expert or episodes."""
    if not isinstance(record, dict) or not record.get('timestamp'):
        raise ValueError('A timestamped decision object is required')
    record = dict(record)
    if record.get('combined_version') == 1:
        windows = record.get('windows')
        if not isinstance(windows, list) or not 1 <= len(windows) <= 150:
            raise ValueError('Combined results need bounded windows')
        labels, rows = [], []
        for window in windows:
            if not isinstance(window, dict):
                raise ValueError('Invalid combined window')
            detections = window.get('detections', [])
            if not isinstance(detections, list) or len(detections) > 4:
                raise ValueError('Invalid combined detections')
            if detections:
                if window.get('status') != 'target_detected':
                    raise ValueError('Detections conflict with window status')
                for detection in detections:
                    if not isinstance(detection, dict) or not isinstance(detection.get('label'), str):
                        raise ValueError('Invalid combined label')
                    label = detection['label']
                    if label not in labels:
                        labels.append(label)
                    rows.append(dict(status='target_detected', reason=window.get('reason'),
                                     label=label, score=detection.get('score'),
                                     source=detection.get('model_id'),
                                     start_seconds=window.get('start_seconds'),
                                     end_seconds=window.get('end_seconds')))
            else:
                if window.get('status') == 'target_detected':
                    raise ValueError('Detected combined window has no candidates')
                rows.append(window)
        if bool(labels) != (record.get('status') == 'target_detected'):
            raise ValueError('Combined summary conflicts with windows')
        # A display list, not a new acoustic class or a cross-expert winner.
        record['label'] = ', '.join(labels) if labels else None
        record['score'], record['scores'] = None, {}
        record['windows'] = rows
        record.pop('events', None)
        record.pop('episodes', None)
        record['warnings'] = [
            'Combined specialist candidates; the displayed label lists accepted sounds, not one winning class.',
            'Window evidence retains each accepted specialist and raw score. Overlapping windows are not sound counts.',
            'Test result timestamp is processing time, not verified physical capture time.',
        ]
        if record.get('multiple_candidate_windows'):
            record['warnings'].append('Several specialists accepted sounds in the same window; overlap or disagreement is unresolved.')
        if record.get('coverage_complete') is False:
            record['quality'] = 'partial_invalid'
            record['warnings'].append('Coverage is incomplete; invalid audio is not quiet.')
    return normalize_event(record, device_id=device_id)


def firebase_value(value):
    """RTDB omits null/empty children and may represent arrays as numeric keys."""
    if isinstance(value, list):
        value = {str(i): item for i, item in enumerate(value)}
    if isinstance(value, dict):
        clean = {k: firebase_value(v) for k, v in value.items()}
        return {k: v for k, v in clean.items() if v is not None} or None
    return value


def publish_verified(client, event):
    if not client.config.writes or client.config.mode == 'disabled':
        raise FirebaseError('Configure Firebase and explicitly enable test publishing')
    # A deterministic child PUT makes a lost acknowledgement safe to retry.
    child = FirebaseClient(replace(client.config, path=client.config.path + '/' + event['event_id']),
                           session=client.session)
    child._request('PUT', payload=event)
    actual = child._request('GET')
    client.session = child.session
    if firebase_value(actual) != firebase_value(event):
        raise FirebaseError('Firebase readback did not match; the result remains queued')


class TestLogSync:
    def __init__(self, root, log, device_id, client):
        self.root = Path(root).resolve()
        self.log = Path(log).resolve()
        if not self.log.is_relative_to(self.root / '.local') or self.log.suffix != '.jsonl':
            raise ValueError('Use a .jsonl test log inside this checkout\'s .local folder')
        normalize_event({'status': 'uncertain'}, device_id=device_id)
        self.device_id, self.client = device_id, client
        self.log.parent.mkdir(parents=True, exist_ok=True)
        # Separate checkpoints by destination and device to avoid false sent states.
        identity = json.dumps([str(self.log), device_id, client.config.mode,
                               client.config.database_url, client.config.namespace, client.config.path])
        self.identity = hashlib.sha256(identity.encode()).hexdigest()
        directory = self.root / '.local/firebase-test-sync'
        directory.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(directory / (self.identity + '.sqlite3'))
        self.db.execute('CREATE TABLE IF NOT EXISTS cursor (id INTEGER PRIMARY KEY, offset INTEGER, anchor TEXT)')
        self.db.execute('INSERT OR IGNORE INTO cursor VALUES (1, 0, "")')
        self.db.execute('CREATE TABLE IF NOT EXISTS outbox (id TEXT PRIMARY KEY, payload TEXT, sent INTEGER DEFAULT 0)')
        self.db.commit()

    def close(self):
        self.db.close()

    def ingest(self, limit=100):
        if not self.log.exists():
            return 0
        if not self.log.resolve().is_relative_to(self.root / '.local'):
            raise ValueError('Test log moved outside .local')
        offset, anchor = self.db.execute('SELECT offset, anchor FROM cursor WHERE id=1').fetchone()
        count = 0
        with self.log.open('rb') as source:
            source.seek(0, 2)
            if source.tell() < offset:
                raise ValueError('Test log was truncated; use a new session filename')
            if offset:
                source.seek(max(0, offset - 4096))
                if hashlib.sha256(source.read(min(offset, 4096))).hexdigest() != anchor:
                    raise ValueError('Test log changed; use a new session filename')
            source.seek(offset)
            for _ in range(limit):
                start = source.tell()
                line = source.readline(MAX_LINE + 1)
                if len(line) > MAX_LINE:
                    raise ValueError('Test result exceeds the 8 MB line limit')
                if not line.endswith(b'\n'):
                    break  # Writer has not finished; never checkpoint partial JSON.
                end = source.tell()
                if line.strip():
                    try:
                        event = dashboard_record(json.loads(line), self.device_id)
                    except (ValueError, TypeError, UnicodeError, KeyError):
                        raise ValueError(f'Invalid result at byte {start}; retained locally, not silently skipped') from None
                    millis = int(datetime.fromisoformat(event['timestamp']).timestamp() * 1000)
                    if not 0 <= millis < 64**8:
                        raise ValueError('Test timestamp is outside the supported range')
                    alphabet = '-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz'
                    stamp = ''
                    for _ in range(8):
                        stamp = alphabet[millis % 64] + stamp
                        millis //= 64
                    digest = hashlib.sha256((self.identity + ':' + str(start)).encode() + line).hexdigest()
                    # Same timestamp prefix ordering as Firebase POST push keys,
                    # so mixed manual/automatic results sort together correctly.
                    event['event_id'] = stamp + digest[:24]
                    payload = json.dumps(event, allow_nan=False)
                    if len(payload.encode()) > 1_500_000:
                        raise ValueError('Sanitized result too large to publish')
                source.seek(max(0, end - 4096))
                anchor = hashlib.sha256(source.read(min(end, 4096))).hexdigest()
                source.seek(end)
                with self.db:
                    if line.strip():
                        self.db.execute('INSERT OR IGNORE INTO outbox(id,payload) VALUES (?,?)',
                                        (event['event_id'], payload))
                        count += 1
                    self.db.execute('UPDATE cursor SET offset=?, anchor=? WHERE id=1', (end, anchor))
        return count

    def flush(self, limit=20):
        sent = 0
        for identity, payload in self.db.execute(
                'SELECT id,payload FROM outbox WHERE sent=0 ORDER BY rowid LIMIT ?', (limit,)).fetchall():
            publish_verified(self.client, json.loads(payload))
            with self.db:
                self.db.execute('UPDATE outbox SET sent=1 WHERE id=?', (identity,))
            sent += 1
        return sent

    def counts(self):
        total, sent = self.db.execute('SELECT count(*), coalesce(sum(sent),0) FROM outbox').fetchone()
        return {'queued_total': total, 'verified_saved': sent, 'pending': total - sent}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--device-id', required=True)
    parser.add_argument('--enable-firebase-writes', action='store_true', required=True)
    parser.add_argument('--once', action='store_true', help='Drain current complete records, then exit')
    args = parser.parse_args(argv)
    sync = None
    try:
        config = FirebaseConfig.from_environment(writes=True)
        if config.mode == 'disabled':
            raise ValueError('Set CE_FIREBASE_MODE and CE_FIREBASE_DATABASE_URL first')
        sync = TestLogSync(ROOT, args.log, args.device_id, FirebaseClient(config))
        print('Publishing complete records from the selected test log; raw audio stays local.', flush=True)
        while True:
            added = sync.ingest()
            failed = False
            try:
                sync.flush()
            except FirebaseError as error:
                failed = True
                print(str(error) + '; retrying queued results.', flush=True)
            counts = sync.counts()
            print(json.dumps(counts), flush=True)
            if args.once and (failed or (added == 0 and counts['pending'] == 0)):
                return 1 if failed else 0
            if not args.once:
                time.sleep(5)
    except KeyboardInterrupt:
        print('Stopped. Pending results remain queued; restart with the same command.')
        return 130
    except ValueError as error:
        print('Sync stopped: ' + str(error) + '. No queued results were deleted.')
        return 1
    except (OSError, sqlite3.Error):
        # Do not print payloads, credential paths, or database responses.
        print('Sync stopped: check the append-only JSONL log, configuration and local disk. No queued results were deleted.')
        return 1
    finally:
        if sync:
            sync.close()


if __name__ == '__main__':
    raise SystemExit(main())
