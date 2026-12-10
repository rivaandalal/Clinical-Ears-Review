import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from dashboard.server import Dashboard, Predictor
from dashboard.firebase import FirebaseClient, FirebaseConfig


class ModelModeTests(unittest.TestCase):
    def test_modes_are_explicit_and_store_actual_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name,classes in [('nonverbal-v1',['Coughing_Audios','background']),('extended-v2',['Gasp_Audios','background'])]:
                path=root/'models'/name;path.mkdir(parents=True)
                (path/'metadata.json').write_text(json.dumps({'classes':classes}))
            stable=root/'models/nonverbal-v1'
            app=Dashboard(root,Predictor(root,stable,root/'.cache/yamnet'),stable,FirebaseClient(FirebaseConfig()))
            status=app.status()
            self.assertEqual(status['default_model'],'stable')
            self.assertEqual({item['id'] for item in status['available_models']},{'stable','extended'})
            with patch.object(Predictor,'__call__',return_value=[{'status':'uncertain','reason':'test'}]) as run:
                events=app.predict(b'test','LOCAL','extended')
                self.assertEqual(events[0]['model_id'],'extended-v2')
                run.assert_called_once()
            self.assertFalse(list((root/'.local/dashboard/uploads').glob('*.wav')))
            with patch.object(Predictor,'__call__') as run:
                with self.assertRaises(ValueError): app.predict(b'test','LOCAL','../../secrets')
                run.assert_not_called()


if __name__=='__main__':unittest.main()
