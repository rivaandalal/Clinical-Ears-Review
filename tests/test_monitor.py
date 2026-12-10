"""Final branch selection, tamper rejection and application dispatch."""
import contextlib
import asyncio
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import numpy as np
import websockets

from clinical_ears.__main__ import main
from clinical_ears.selection import ROOT, selected_model, require_selected
from dashboard.server import Dashboard, Predictor
from dashboard.firebase import FirebaseClient, FirebaseConfig
from dashboard.events import EventStore
from dashboard.stream_log import StreamLog


class MonitorTests(unittest.TestCase):
    def test_all_final_files_are_verified_and_policy_tamper_is_rejected(self):
        model = selected_model()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(model, (root / 'models' / model.name).resolve())
            shutil.copyfile(ROOT / 'models/active.json', root / 'models/active.json')
            self.assertEqual(selected_model(root), (root / 'models' / model.name).resolve())
            policy = root / 'models' / model.name / 'experts/candidate/thresholds.json'
            policy.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'artifact changed'):
                selected_model(root)

    def test_alternate_model_and_out_of_scope_commands_fail_before_inference(self):
        commands = [ ['predict', 'a.wav', '--model-dir', str(ROOT/'models/nonverbal-v1')],
                     ['combined', 'a.wav', '--bundle-dir', str(ROOT/'models/combined-v1')],
                     ['combined', 'a.wav', '--recording-type', 'auscultation'],
                     ['respiratory', 'a.wav', '--recording-type', 'auscultation'] ]
        with patch('clinical_ears.combined.analyze_combined') as analyze, contextlib.redirect_stderr(io.StringIO()):
            for args in commands:
                self.assertEqual(main(args), 1)
            analyze.assert_not_called()

    def test_each_file_command_uses_the_identical_final_bundle(self):
        for command in ('predict', 'analyze', 'combined'):
            with patch('clinical_ears.combined.analyze_combined', return_value={'status':'uncertain'}) as analyze, patch('clinical_ears.runtime.emit'):
                self.assertEqual(main([command, 'a.wav']), 0)
            self.assertEqual(analyze.call_args.args[0].bundle_dir, require_selected())

    def test_stream_uses_combined_backend_and_saved_policies(self):
        with patch('clinical_ears.resources.guard'), patch('clinical_ears.runtime.monitor', new_callable=AsyncMock) as monitor:
            self.assertEqual(main(['stream', '--url', 'ws://localhost:81', '--confirm-pcm16']), 0)
        backend = monitor.call_args.kwargs['combined_backend']
        self.assertEqual(backend.model_dir, require_selected())
        self.assertEqual(backend.configs['nonverbal-v1'].class_thresholds['Coughing_Audios'], 0.380135715007782)
        self.assertFalse(backend.loaded)

    def test_dashboard_offers_only_final_and_rejects_old_choices(self):
        model = selected_model()
        app = Dashboard(ROOT, lambda _: [], model, FirebaseClient(FirebaseConfig()))
        status = app.status()
        self.assertEqual([row['id'] for row in status['available_models']], ['final'])
        self.assertEqual(status['model']['id'], model.name)
        self.assertEqual(len(status['model']['classes']), 10)
        with self.assertRaisesRegex(ValueError, 'available model'):
            app.predict(b'', 'LOCAL', 'stable')

    def test_dashboard_preserves_simultaneous_candidates(self):
        model = selected_model()
        record = {'status':'target_detected', 'combined_version':1, 'model_id':model.name,
                  'windows':[{'status':'target_detected', 'reason':'multiple_expert_candidates',
                              'start_seconds':0, 'end_seconds':10,
                              'detections':[{'label':'Coughing_Audios','score':.8}, {'label':'Crying_Audios','score':.7}]}]}
        completed = SimpleNamespace(returncode=0, stdout=json.dumps(record), stderr='')
        with patch('soundfile.info', return_value=SimpleNamespace(format='WAV',duration=10,channels=1)), patch('dashboard.server.subprocess.run', return_value=completed):
            results = Predictor(ROOT, model, ROOT/'.cache/yamnet')(Path('sample.wav'))
        self.assertEqual([row['label'] for row in results], ['Coughing_Audios','Crying_Audios'])
        self.assertTrue(all(row['model_id'] == model.name for row in results))

    def test_stream_log_keeps_all_candidates_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / '.local').mkdir()
            log = root / '.local/stream.jsonl'
            record = {'timestamp':'2026-10-13T10:00:00Z', 'status':'target_detected',
                      'model_id':selected_model().name, 'label':None,
                      'detections':[{'label':'Coughing_Audios','score':.8}, {'label':'Crying_Audios','score':.7}]}
            log.write_text(json.dumps(record)+'\n')
            store = EventStore(root / '.local/events.json')
            reader = StreamLog(root, log)
            self.assertEqual(reader.import_recent(store)['imported'], 2)
            self.assertEqual(reader.import_recent(store)['imported'], 0)
            self.assertEqual({r['label'] for r in store.recent()}, {'Coughing_Audios','Crying_Audios'})


class MonitorStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_passes_native_pcm_to_combined_without_loading_legacy_head(self):
        from clinical_ears import runtime
        from clinical_ears.core import DecisionConfig
        from unittest.mock import Mock
        payload = (np.sin(np.arange(16000) * .1) * 3000).astype('<i2').tobytes()
        backend = Mock()
        backend.configs = {'core': DecisionConfig()}
        backend.model_dir = selected_model()
        backend.classify.return_value = {'status':'uncertain','reason':'fixture'}
        async def sender(socket):
            await socket.send(payload[:31])
            await socket.send(payload[31:])
            await socket.wait_closed()
        async with websockets.serve(sender, '127.0.0.1', 0) as server:
            args = runtime.parser().parse_args(['stream', '--url', f'ws://127.0.0.1:{server.sockets[0].getsockname()[1]}',
                                               '--sample-rate','16000','--window','1','--hop','1','--seconds','.15'])
            with patch.object(runtime, 'settings', side_effect=AssertionError('Legacy model selected')), patch.object(runtime, 'emit'):
                await asyncio.wait_for(runtime.monitor(args, combined_backend=backend), 3)
        backend.classify.assert_called_once()
        raw, rate = backend.classify.call_args.args
        np.testing.assert_array_equal(raw, np.frombuffer(payload, dtype='<i2').astype(np.float32)/32768)
        self.assertEqual(rate, 16000)


if __name__ == '__main__':
    unittest.main()
