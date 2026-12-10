"""Bounded durable publication queue; unverified records are never evicted."""
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from dashboard.monitor_records import normalize_event


def utcnow():
    return datetime.now(timezone.utc).isoformat()


class OutboxFull(RuntimeError):
    pass


class Outbox:
    def __init__(self, path, pending_limit=2000, verified_limit=500):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.pending_limit, self.verified_limit = pending_limit, verified_limit
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=2)
        self.db.execute('PRAGMA auto_vacuum=FULL')
        self.db.execute('PRAGMA max_page_count=16384')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('''CREATE TABLE IF NOT EXISTS outbox (
            sequence INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE NOT NULL,
            payload TEXT NOT NULL, returned TEXT, state TEXT NOT NULL DEFAULT 'pending',
            attempts INTEGER NOT NULL DEFAULT 0, error TEXT, verified_at TEXT, cloud_key TEXT)''')
        self.db.execute('''CREATE TABLE IF NOT EXISTS trials (
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, segment_id TEXT,
            timestamp TEXT, expected_label TEXT, review TEXT, offset_seconds REAL)''')
        self.db.commit()

    def append(self, event):
        clean = normalize_event(event)
        payload = json.dumps(clean, allow_nan=False, sort_keys=True)
        if len(payload.encode()) > 32000:
            raise OutboxFull('Result exceeds the 32 KB metadata limit')
        with self.lock, self.db:
            prior = self.db.execute('SELECT payload FROM outbox WHERE event_id=?', (clean['event_id'],)).fetchone()
            if prior:
                if prior[0] != payload:
                    raise ValueError('Event identity collision; existing result preserved')
                return clean
            pending = self.db.execute("SELECT count(*) FROM outbox WHERE state!='verified'").fetchone()[0]
            if pending >= self.pending_limit:
                raise OutboxFull('Outbox is full; capture stopped. Restore Firebase before continuing.')
            self.db.execute('INSERT INTO outbox(event_id,payload) VALUES (?,?)', (clean['event_id'], payload))
        return clean

    def next_pending(self):
        with self.lock:
            row = self.db.execute("SELECT payload FROM outbox WHERE state!='verified' ORDER BY sequence LIMIT 1").fetchone()
            return json.loads(row[0]) if row else None

    def failed(self, event_id, message):
        with self.lock, self.db:
            self.db.execute("UPDATE outbox SET state='failed',attempts=attempts+1,error=? WHERE event_id=?",
                            (message[:250], event_id))

    def verified(self, event, key, returned):
        clean = normalize_event(returned)
        if clean != normalize_event(event):
            raise ValueError('Read-back mismatch')
        now = utcnow()
        with self.lock, self.db:
            self.db.execute("UPDATE outbox SET state='verified',returned=?,verified_at=?,cloud_key=?,error=NULL,attempts=attempts+1 WHERE event_id=?",
                            (json.dumps(clean, allow_nan=False), now, key, event['event_id']))
            # Repeated connection status must not evict the recording history.
            self.db.execute("""DELETE FROM outbox WHERE state='verified' AND sequence NOT IN (
                SELECT sequence FROM outbox WHERE state='verified' AND json_extract(payload,'$.record_kind')='window'
                ORDER BY sequence DESC LIMIT ?) AND sequence NOT IN (
                SELECT sequence FROM outbox WHERE state='verified' AND coalesce(json_extract(payload,'$.record_kind'),'')!='window'
                ORDER BY sequence DESC LIMIT 100)""", (self.verified_limit,))
        return now

    def recent(self, limit=100, before=None, kind=None):
        with self.lock:
            rows = self.db.execute("SELECT sequence,payload,returned,state,attempts,error,verified_at,cloud_key FROM outbox WHERE sequence < ? AND (? IS NULL OR json_extract(payload,'$.record_kind')=?) ORDER BY sequence DESC LIMIT ?", (before or 2**63-1, kind, kind, min(limit, 600))).fetchall()
        return [dict(sequence=sequence, event=json.loads(returned or payload), publication=state, attempts=attempts,
                     error=error, verified_at=when, firebase_key=key,
                     source='firebase_readback' if returned else 'local_outbox')
                for sequence, payload, returned, state, attempts, error, when, key in rows]

    def counts(self):
        with self.lock:
            return dict(self.db.execute('SELECT state,count(*) FROM outbox GROUP BY state').fetchall())

    def trial(self, session, segment, expected, review, offset):
        if expected not in {'quiet', 'background', 'cough', 'sneeze', 'throat_clearing', 'cry', 'scream', 'snore', 'moan', 'gasp', 'panting'}:
            raise ValueError('Choose a listed expected sound')
        if review not in {'unreviewed', 'heard_as_expected', 'miss', 'false_positive', 'uncertain'}:
            raise ValueError('Choose a listed review state')
        with self.lock, self.db:
            if self.db.execute('SELECT count(*) FROM trials').fetchone()[0] >= 10000:
                raise ValueError('Local trial log is full; export it before adding trials')
            self.db.execute('INSERT INTO trials(session_id,segment_id,timestamp,expected_label,review,offset_seconds) VALUES (?,?,?,?,?,?)',
                            (session, segment, utcnow(), expected, review, offset))

    def trials(self):
        with self.lock:
            cursor = self.db.execute('SELECT * FROM trials ORDER BY id DESC LIMIT 500')
            return [dict(zip([c[0] for c in cursor.description], row)) for row in cursor]
