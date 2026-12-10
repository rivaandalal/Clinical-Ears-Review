"""Import a bounded tail of an explicitly selected local stream log."""
import hashlib
import json
from pathlib import Path
import threading
from dashboard.events import normalize_event

class StreamLog:
    def __init__(self, root, path, device_id='ESP32'):
        self.root=Path(root).resolve()
        self.path=Path(path).resolve()
        if not self.path.is_relative_to(self.root/'.local') or self.path.suffix!='.jsonl':
            raise ValueError('Stream log must be a .jsonl file inside this checkout’s .local folder')
        normalize_event({'status':'uncertain'},device_id=device_id)
        self.device_id=device_id
        self.lock=threading.Lock()

    def import_recent(self, store):
        with self.lock:
            if not self.path.exists():
                return {'state':'waiting','imported':0}
            # Revalidate a symlink replacement before every read.
            if not self.path.resolve().is_relative_to(self.root/'.local'):
                raise ValueError('Stream log moved outside .local')
            with self.path.open('rb') as stream:
                stream.seek(0,2);size=stream.tell();start=max(0,size-256_000);stream.seek(start)
                data=stream.read(256_000)
            if start:
                data=data.split(b'\n',1)[-1]
            lines=data.split(b'\n')[:-1][-200:]
            existing={r['event_id'] for r in store.recent()};count=0;invalid=0
            for line in lines:
                if not line.strip():continue
                identity='stream-'+hashlib.sha256(line).hexdigest()[:32]
                if identity in existing:continue
                try:
                    record=json.loads(line)
                    # Timestamp must originate from the stream, not a new refresh time.
                    if not isinstance(record,dict) or not record.get('timestamp'):raise ValueError('Timestamp missing')
                    detections = record.get('detections')
                    if record.get('status') == 'target_detected' and isinstance(detections, list) and detections:
                        events = [normalize_event(dict(record, event_id=identity+'-'+str(i),
                                  label=item['label'], score=item.get('score')), device_id=self.device_id)
                                  for i, item in enumerate(detections)]
                    else:
                        record['event_id']=identity
                        events=[normalize_event(record,device_id=self.device_id)]
                except (ValueError,TypeError,UnicodeError,KeyError):
                    invalid+=1;continue
                for event in events:
                    if event['event_id'] not in existing:
                        store.append(event);existing.add(event['event_id']);count+=1
            return {'state':'reading','imported':count,'skipped_invalid':invalid,'live_connection_verified':False}
