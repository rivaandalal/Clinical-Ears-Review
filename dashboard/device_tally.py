"""Local, human-counted trials. Metrics measure sound presence, not event counting."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
import threading

SOUNDS = (
    ('cough', 'Cough', 'Coughing_Audios', 'nonverbal-v1'),
    ('sneeze', 'Sneeze', 'Sneezing_Audios', 'nonverbal-v1'),
    ('throat_clearing', 'Throat clearing', 'Throat_Clearing_Audios', 'nonverbal-v1'),
    ('cry', 'Cry', 'Crying_Audios', 'vocal-expanded-v1'),
    ('scream', 'Scream', 'Screaming_Audios', 'vocal-expanded-v1'),
    ('snore', 'Snore', 'Snoring_Audios', 'vocal-expanded-v1'),
    ('moan', 'Moan', 'Moaning_Audios', 'vocal-expanded-v1'),
    ('gasp', 'Gasp', 'Gasp_Audios', 'vocal-expanded-v1'),
    ('panting', 'Heavy breathing / panting', 'Panting_Audios', 'heavy-breathing-v1'),
)
KEYS = {row[0] for row in SOUNDS}
EXPERTS = {row[3] for row in SOUNDS}


def now():
    return datetime.now(timezone.utc).isoformat()


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(trials):
    """One-vs-rest sound presence in disjoint trials; uncertainty never earns TN."""
    reviewed = [t for t in trials if t['state'] == 'reviewed']
    rows = []
    for key, name, _, _ in SOUNDS:
        tp = fp = fn = tn = abstentions = abstained_negative = actual_count = 0
        for trial in reviewed:
            count = trial['actual'][key]
            actual_count += count
            positive = count > 0
            prediction = trial['prediction']
            detected = key in prediction['detected']
            uncertain = key in prediction['abstained']
            abstentions += int(uncertain)
            if detected:
                tp += int(positive)
                fp += int(not positive)
            elif positive:
                fn += 1  # An uncertain positive remains a miss.
            elif uncertain:
                abstained_negative += 1
            else:
                tn += 1
        rows.append(dict(key=key, name=name, actual_count=actual_count,
                         positive_trials=tp+fn, detected_trials=tp+fp,
                         tp=tp, fp=fp, fn=fn, tn=tn, abstentions=abstentions,
                         abstained_negative=abstained_negative,
                         precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                         f1=ratio(2*tp, 2*tp+fp+fn), accuracy=ratio(tp+tn, len(reviewed))))
    tp, fp, fn = (sum(row[k] for row in rows) for k in ('tp', 'fp', 'fn'))
    exact = sum(set(t['prediction']['detected']) == {k for k, v in t['actual'].items() if v}
                and not t['prediction']['abstained'] for t in reviewed)
    return dict(reviewed=len(reviewed), unreviewed=sum(t['state'] in {'pending','ready'} for t in trials),
                excluded=sum(t['state'] == 'excluded' for t in trials),
                quiet_trials=sum(t['context'] == 'quiet' for t in reviewed),
                background_trials=sum(t['context'] == 'background' for t in reviewed),
                total_actual=sum(r['actual_count'] for r in rows), exact_trials=exact,
                accuracy=ratio(exact,len(reviewed)), precision=ratio(tp,tp+fp),
                recall=ratio(tp,tp+fn), f1=ratio(2*tp,2*tp+fp+fn),
                abstained_trials=sum(bool(t['prediction']['abstained']) for t in reviewed),
                per_class=rows)


class TallyStore:
    """Bounded independent SQLite evidence; outbox pruning cannot erase reviewed trials."""
    def __init__(self, path, bundle_sha256, limit=2000, policy_id="original", routes=None):
        self.sounds = tuple((key,name,label,routes[label] if routes is not None else expert) for key,name,label,expert in SOUNDS)
        self.experts = {row[3] for row in self.sounds}
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.bundle_sha256, self.limit, self.policy_id = bundle_sha256, limit, policy_id
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False, timeout=2)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('PRAGMA max_page_count=16384')
        self.db.execute('''CREATE TABLE IF NOT EXISTS tally_trials (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            session_id TEXT NOT NULL, segment_id TEXT NOT NULL,
            start_seconds REAL NOT NULL, end_seconds REAL NOT NULL,
            state TEXT NOT NULL, reason TEXT, event_id TEXT UNIQUE,
            prediction TEXT, evidence TEXT, verified INTEGER NOT NULL DEFAULT 0,
            actual TEXT, context TEXT, revision INTEGER NOT NULL DEFAULT 0)''')
        self.db.execute('''CREATE TABLE IF NOT EXISTS tally_reviews (
            trial_id INTEGER NOT NULL, revision INTEGER NOT NULL, timestamp TEXT NOT NULL,
            actual TEXT, context TEXT, state TEXT NOT NULL, PRIMARY KEY(trial_id,revision))''')
        if 'policy_id' not in {row[1] for row in self.db.execute('PRAGMA table_info(tally_trials)')}:
            self.db.execute("ALTER TABLE tally_trials ADD COLUMN policy_id TEXT NOT NULL DEFAULT 'original'")
        self.db.commit()
        self._cache = None
        with self.db:
            self.db.execute("UPDATE tally_trials SET state='excluded',reason=?,updated_at=? WHERE state='pending'",
                            ('Service restarted before this trial completed',now()))

    def _active(self):
        return self.db.execute("SELECT * FROM tally_trials WHERE state IN ('pending','ready') AND policy_id=? ORDER BY id DESC LIMIT 1",(self.policy_id,)).fetchone()

    def _exclude(self, trial_id, reason):
        self.db.execute("UPDATE tally_trials SET state='excluded',reason=?,updated_at=? WHERE id=?", (reason,now(),trial_id))
        self._cache = None

    def begin(self, session, segment, offset):
        if not session or not segment or type(offset) not in (int,float) or not math.isfinite(offset) or offset < 0:
            raise ValueError('Wait for current microphone audio before starting a trial')
        # Align to the existing two-second hop; leave 2–4 s to prepare. No model changes.
        start = math.ceil(offset / 2) * 2 + 2
        with self.lock, self.db:
            if self._active():
                raise ValueError('Confirm or exclude the current trial before starting another')
            if self.db.execute('SELECT count(*) FROM tally_trials').fetchone()[0] >= self.limit:
                raise ValueError('Local tally storage is full; export it before continuing. No history was removed.')
            overlap = self.db.execute('''SELECT 1 FROM tally_trials WHERE session_id=? AND segment_id=?
                AND start_seconds < ? AND end_seconds > ? LIMIT 1''', (session,segment,start+10,start)).fetchone()
            if overlap:
                raise ValueError('Wait until the previous trial interval has ended')
            timestamp = now()
            cursor = self.db.execute('''INSERT INTO tally_trials
                (created_at,updated_at,session_id,segment_id,start_seconds,end_seconds,state,policy_id)
                VALUES (?,?,?,?,?,?,'pending',?)''', (timestamp,timestamp,session,segment,start,start+10,self.policy_id))
            self._cache = None
            return cursor.lastrowid

    def interrupt(self, reason):
        with self.lock, self.db:
            row = self._active()
            if row and row['state'] == 'pending':
                self._exclude(row['id'],reason)

    def advance(self, state):
        with self.lock, self.db:
            row = self._active()
            if not row or row['state'] != 'pending':
                return
            if (not state['running'] or row['session_id'] != state['session_id']
                    or row['segment_id'] != state['segment_id']):
                self._exclude(row['id'],'Capture stopped or the audio segment changed')
            elif (datetime.now(timezone.utc)-datetime.fromisoformat(row['created_at'])).total_seconds() > 60:
                self._exclude(row['id'],'No complete result within 60 seconds; trial excluded')

    def observe(self, event):
        with self.lock, self.db:
            row = self._active()
            if not row or row['state'] != 'pending' or event.get('session_id') != row['session_id'] or event.get('segment_id') != row['segment_id']:
                return
            if event.get('record_kind') == 'gap':
                # A backlog drop outside our selected window does not invalidate it.
                if event.get('reason') == 'inference_backlog_window_dropped' and event.get('segment_offset_start') != row['start_seconds']:
                    return
                self._exclude(row['id'],'Audio / inference gap: '+event.get('reason','unavailable'))
                return
            if event.get('record_kind') != 'window' or event.get('segment_offset_start') != row['start_seconds'] or event.get('segment_offset_end') != row['end_seconds']:
                return
            if (datetime.now(timezone.utc)-datetime.fromisoformat(row['created_at'])).total_seconds() > 60:
                self._exclude(row['id'],'Model result exceeded the 60-second trial deadline')
                return
            experts = {r['model_id']:r for r in event.get('specialist_results',[])}
            covered = any(i.get('start_seconds',math.inf) <= row['start_seconds'] and i.get('end_seconds',-1) >= row['end_seconds'] for i in event.get('observation_coverage',[]))
            if (event.get('bundle_sha256') != self.bundle_sha256 or event.get('decision_policy_id','original') != row['policy_id'] or not covered or event.get('coverage_complete') is not True
                    or not self.experts <= experts.keys() or any(experts[k].get('status') not in {'target_detected','no_target_detected','uncertain'} for k in self.experts)):
                self._exclude(row['id'],'Incomplete audio/model coverage or a different model; not scored')
                return
            accepted = {(d['label'],d['model_id']) for d in event.get('detections',[])}
            detected = [key for key,_,label,expert in self.sounds if (label,expert) in accepted]
            abstained = [key for key,_,_,expert in self.sounds if experts[expert]['status'] == 'uncertain']
            prediction = dict(detected=detected,abstained=abstained,status=event['status'],reason=event['reason'])
            self.db.execute('''UPDATE tally_trials SET state='ready',event_id=?,prediction=?,evidence=?,updated_at=? WHERE id=?''',
                            (event['event_id'],json.dumps(prediction),json.dumps(event,allow_nan=False),now(),row['id']))
            self._cache = None

    def verified(self, event_id):
        with self.lock, self.db:
            changed = self.db.execute('UPDATE tally_trials SET verified=1 WHERE event_id=? AND verified=0',(event_id,)).rowcount
            if changed:
                self._cache = None

    def review(self, trial_id, actual, context):
        if type(trial_id) is not int or not isinstance(actual,dict) or set(actual) != KEYS:
            raise ValueError('Enter a tally for each of the nine sounds')
        if any(type(v) is not int or not 0 <= v <= 100 for v in actual.values()):
            raise ValueError('Each tally must be a whole number from 0 to 100')
        if context not in {'targets','quiet','background'} or (any(actual.values()) != (context == 'targets')):
            raise ValueError('Use target sounds for positive tallies; choose quiet or background when every tally is zero')
        with self.lock, self.db:
            row = self.db.execute('SELECT * FROM tally_trials WHERE id=?',(trial_id,)).fetchone()
            if not row or row['state'] not in {'ready','reviewed','excluded'} or not row['prediction']:
                raise ValueError('Only a completed, available trial can be reviewed')
            if self.db.execute('SELECT count(*) FROM tally_reviews').fetchone()[0] >= 10000:
                raise ValueError('Local review audit is full; export it before adding reviews')
            revision, timestamp = row['revision']+1, now()
            data = json.dumps(actual,sort_keys=True)
            self.db.execute("UPDATE tally_trials SET state='reviewed',actual=?,context=?,revision=?,updated_at=? WHERE id=?",(data,context,revision,timestamp,trial_id))
            self.db.execute('INSERT INTO tally_reviews VALUES (?,?,?,?,?,?)',(trial_id,revision,timestamp,data,context,'reviewed'))
            self._cache = None

    def exclude(self, trial_id):
        if type(trial_id) is not int:
            raise ValueError('Choose a trial')
        with self.lock, self.db:
            row = self.db.execute('SELECT * FROM tally_trials WHERE id=?',(trial_id,)).fetchone()
            if not row or row['state'] == 'excluded':
                raise ValueError('Choose a current or reviewed trial')
            if self.db.execute('SELECT count(*) FROM tally_reviews').fetchone()[0] >= 10000:
                raise ValueError('Local review audit is full; export it before adding reviews')
            revision = row['revision']+1
            self._exclude(trial_id,'Human excluded: unsure of actual sounds or trial cancelled')
            self.db.execute('UPDATE tally_trials SET revision=? WHERE id=?',(revision,trial_id))
            self.db.execute('INSERT INTO tally_reviews VALUES (?,?,?,?,?,?)',(trial_id,revision,now(),row['actual'],row['context'],'excluded'))

    @staticmethod
    def _decode(row):
        result = dict(row)
        for key in ('prediction','actual','evidence'):
            if key in result and result[key] is not None:
                result[key] = json.loads(result[key])
        result['verified'] = bool(result['verified'])
        return result

    def snapshot(self):
        with self.lock:
            if self._cache is None:
                rows = self.db.execute('''SELECT id,created_at,updated_at,session_id,segment_id,start_seconds,end_seconds,
                    state,reason,event_id,prediction,verified,actual,context,revision,policy_id FROM tally_trials ORDER BY id DESC''').fetchall()
                trials = [self._decode(row) for row in rows]
                self._cache = dict(metrics=metrics([t for t in trials if t['policy_id']==self.policy_id]),policy_id=self.policy_id,trials=trials[:100],total_trials=len(trials),limit=self.limit,
                                   bundle_sha256=self.bundle_sha256,
                                   sounds=[dict(key=k,name=n) for k,n,_,_ in SOUNDS])
            return self._cache

    def export(self):
        with self.lock:
            rows = self.db.execute('SELECT * FROM tally_trials ORDER BY id').fetchall()
            audit = [dict(row) for row in self.db.execute('SELECT * FROM tally_reviews ORDER BY trial_id,revision')]
            for row in audit:
                if row['actual'] is not None:
                    row['actual'] = json.loads(row['actual'])
            return dict(schema_version=1, exported_at=now(), scope='Local supervised trials; not clinical validation',
                        unit='Sound presence per non-overlapping 10-second trial; actual counts are human-entered',
                        uncertainty='Positive abstentions are misses; negative abstentions do not earn true negatives or accuracy',
                        active_policy_id=self.policy_id,metrics=self.snapshot()['metrics'],
                        metrics_by_policy={key:metrics([self._decode(row) for row in rows if row['policy_id']==key]) for key in {r['policy_id'] for r in rows}},
                        trials=[self._decode(row) for row in rows], review_audit=audit)
