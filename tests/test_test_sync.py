"""Durability and dashboard readback tests; no physical device or production DB."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.parse import urlsplit
from urllib.request import urlopen

from dashboard.firebase import FirebaseClient, FirebaseConfig, FirebaseError
from dashboard.server import Dashboard, handler_class
from dashboard.test_sync import TestLogSync, dashboard_record, firebase_value


def record(status='uncertain', **extra):
    return dict(timestamp='2026-10-12T10:00:00+00:00', status=status,
                reason='test_fixture', model_id='nonverbal-v1', **extra)


class SyncTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / '.local').mkdir()
        self.log = self.root / '.local/session.jsonl'
        self.remote = {}
        self.fail_readback = False
        self.deny = False
        owner = self

        class Rest(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, value, code=200):
                self.send_response(code)
                self.end_headers()
                self.wfile.write(json.dumps(value).encode())

            def do_PUT(self):
                if owner.deny:
                    return self.reply({}, 403)
                key = urlsplit(self.path).path.rsplit('/', 1)[-1][:-5]
                owner.remote[key] = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                self.reply(owner.remote[key])

            def do_GET(self):
                if owner.deny:
                    return self.reply({}, 403)
                path = urlsplit(self.path).path
                if path.endswith('/events.json'):
                    return self.reply(owner.remote or None)
                key = path.rsplit('/', 1)[-1][:-5]
                if owner.fail_readback:
                    return self.reply({}, 503)
                # Mimic RTDB removing nulls and empty containers on readback.
                self.reply(firebase_value(owner.remote.get(key)))

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Rest)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.client = FirebaseClient(FirebaseConfig(mode='emulator',
            database_url=f'http://127.0.0.1:{self.server.server_port}',
            namespace='demo-clinical-ears', writes=True))
        self.sync = TestLogSync(self.root, self.log, 'ESP32-001', self.client)

    def tearDown(self):
        self.sync.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.tmp.cleanup()

    def write(self, records):
        with self.log.open('a') as stream:
            for item in records:
                stream.write(json.dumps(item) + '\n')

    def test_all_states_reach_dashboard_api_without_private_fields(self):
        self.write([record('target_detected', label='Sneezing_Audios', score=.9),
                    record('no_target_detected', audio_state='quiet'),
                    record('no_target_detected', audio_state='background'),
                    record(), record('stream_unavailable'), record('resource_stop'),
                    record('monitoring_stopped', source='/private/audio.wav', audio='private')])
        self.assertEqual(self.sync.ingest(), 7)
        self.assertEqual(self.sync.flush(), 7)
        app = Dashboard(self.root, None, self.root/'models/nonverbal-v1', self.client)
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler_class(app))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f'http://127.0.0.1:{server.server_port}/api/events') as response:
                payload = json.loads(response.read())
        finally:
            server.shutdown(); server.server_close(); thread.join()
        self.assertEqual(payload['connection']['state'], 'connected')
        self.assertEqual(len(payload['firebase']), 7)
        self.assertEqual(payload['connection']['skipped_invalid_events'], 0)
        self.assertEqual({r['device_id'] for r in payload['firebase']}, {'ESP32-001'})
        self.assertNotIn('/private', json.dumps(self.remote))
        self.assertNotIn('"audio":', json.dumps(self.remote))

    def test_lost_acknowledgement_restart_reuses_same_remote_key(self):
        self.write([record()]); self.sync.ingest()
        self.fail_readback = True
        with self.assertRaises(FirebaseError): self.sync.flush()
        self.assertEqual(len(self.remote), 1)
        self.assertEqual(self.sync.counts()['pending'], 1)
        self.sync.close()
        self.sync = TestLogSync(self.root, self.log, 'ESP32-001', self.client)
        self.assertEqual(self.sync.ingest(), 0)
        self.fail_readback = False
        self.assertEqual(self.sync.flush(), 1)
        self.assertEqual(len(self.remote), 1)
        self.assertEqual(self.sync.counts()['pending'], 0)

    def test_denial_keeps_pending_results(self):
        self.write([record()]); self.sync.ingest(); self.deny = True
        with self.assertRaises(FirebaseError): self.sync.flush()
        self.assertEqual(self.sync.counts()['pending'], 1)
        self.assertFalse(self.remote)

    def test_partial_write_waits_and_truncation_is_rejected(self):
        self.log.write_text(json.dumps(record()))
        self.assertEqual(self.sync.ingest(), 0)
        with self.log.open('a') as stream: stream.write('\n')
        self.assertEqual(self.sync.ingest(), 1)
        self.log.write_text('')
        with self.assertRaises(ValueError): self.sync.ingest()

    def test_bad_line_not_skipped_and_previous_results_remain_queued(self):
        self.write([record()])
        with self.log.open('a') as stream: stream.write('{broken}\n')
        with self.assertRaises(ValueError): self.sync.ingest()
        self.assertEqual(self.sync.counts()['pending'], 1)

    def test_more_than_dashboard_tail_is_ingested_without_loss(self):
        self.write([record() for _ in range(250)])
        self.assertEqual(self.sync.ingest(), 100)
        self.assertEqual(self.sync.ingest(), 100)
        self.assertEqual(self.sync.ingest(), 50)
        self.assertEqual(self.sync.counts()['queued_total'], 250)

    def test_combined_candidates_keep_scores_and_no_invented_episodes(self):
        combined = record('target_detected', combined_version=1, coverage_complete=False,
            multiple_candidate_windows=1, labels=['Sneezing_Audios','Gasp_Audios'], label=None,
            duration_seconds=10, source='/private/test.wav', windows=[{
                'status':'target_detected','reason':'multiple_expert_candidates',
                'start_seconds':0,'end_seconds':10,'detections':[
                    {'label':'Sneezing_Audios','model_id':'nonverbal-v1','score':.8},
                    {'label':'Gasp_Audios','model_id':'vocal-expanded-v1','score':.9}]}])
        combined['model_id'] = 'combined-v1'
        event = dashboard_record(combined, 'ESP32-001')
        self.assertEqual(event['label'], 'Sneezing_Audios, Gasp_Audios')
        self.assertIsNone(event['score'])
        self.assertNotIn('events', event)
        self.assertNotIn('episodes', event)
        self.assertEqual(event['quality'], 'partial_invalid')
        self.assertEqual(event['windows'][1]['source'], 'vocal-expanded-v1')
        self.write([combined]); self.sync.ingest(); self.sync.flush()
        app = Dashboard(self.root, None, self.root/'models/nonverbal-v1', self.client)
        result = app.events()['firebase'][0]
        self.assertEqual(result['windows'][1]['score'], .9)
        self.assertEqual(result['model_id'], 'combined-v1')

    def test_no_label_is_manufactured_for_non_target_combined_states(self):
        for status, reason in [('no_target_detected','silence'),
                               ('no_target_detected','all_experts_background'),
                               ('uncertain','experts_uncertain_or_disagree'),
                               ('stream_unavailable','expert_unavailable')]:
            item = record(status, combined_version=1, windows=[
                dict(status=status, reason=reason, detections=[], start_seconds=0,end_seconds=10)])
            item['reason'] = reason
            event = dashboard_record(item, 'ESP32-001')
            self.assertEqual(event['status'], status)
            self.assertIsNone(event['label'])
            self.assertEqual(event['reason'], reason)


if __name__ == '__main__':
    unittest.main()
