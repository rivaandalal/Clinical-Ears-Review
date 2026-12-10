import json
from pathlib import Path
import tempfile
import unittest
from dashboard.events import EventStore
from dashboard.stream_log import StreamLog

class StreamLogTests(unittest.TestCase):
    def test_import_is_sanitized_deduplicated_and_waits_for_complete_line(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'.local').mkdir();path=root/'.local/stream.jsonl';store=EventStore(root/'.local/events.json')
            reader=StreamLog(root,path)
            self.assertEqual(reader.import_recent(store)['state'],'waiting')
            record={'timestamp':'2026-10-07T10:00:00Z','status':'no_target_detected','reason':'silence','source':'/private/audio.wav','model_id':'nonverbal-v1'}
            path.write_text(json.dumps(record));self.assertEqual(reader.import_recent(store)['imported'],0)
            with path.open('a') as f:f.write('\n')
            self.assertEqual(reader.import_recent(store)['imported'],1)
            self.assertEqual(reader.import_recent(store)['imported'],0)
            event=store.recent()[0];self.assertNotIn('source',event);self.assertEqual(event['model_id'],'nonverbal-v1');self.assertEqual(event['device_id'],'ESP32');self.assertIsNone(event['label'])
            self.assertEqual(EventStore(store.path).get(event['event_id']),event)

    def test_tail_is_bounded(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'.local').mkdir();path=root/'.local/stream.jsonl'
            path.write_text(''.join(json.dumps({'timestamp':'2026-10-07T10:00:00Z','status':'uncertain','reason':str(i)})+'\n' for i in range(500)))
            store=EventStore(root/'.local/events.json');reader=StreamLog(root,path)
            self.assertEqual(reader.import_recent(store)['imported'],200);self.assertEqual(len(store.recent()),200)

    def test_outside_path_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):StreamLog(Path(folder),Path(folder)/'outside.jsonl')
