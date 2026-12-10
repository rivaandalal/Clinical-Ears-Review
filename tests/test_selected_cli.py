"""The user command must use the selected model's checksum-bound decision policy."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from clinical_ears.__main__ import main
from clinical_ears.policy import prediction_arguments
from clinical_ears.selection import selected_model

class SelectedModelTests(unittest.TestCase):
    def test_modified_selection_metadata_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);bundle=root/'models/example';bundle.mkdir(parents=True)
            metadata=b'{}';(bundle/'metadata.json').write_bytes(metadata)
            (root/'models/active.json').write_text(json.dumps({'directory':'models/example','metadata_sha256':hashlib.sha256(metadata).hexdigest()}))
            self.assertEqual(selected_model(root),bundle.resolve())
            (bundle/'metadata.json').write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError,'metadata changed'):selected_model(root)

    def test_policy_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);policy={'thresholds':{'cough':.8},'margin':.1,'silence_dbfs':-55,'fit_split':'val','test_used_for_selection':False}
            raw=json.dumps(policy).encode();(root/'decision_policy.json').write_bytes(raw)
            (root/'metadata.json').write_text(json.dumps({'decision_policy_sha256':hashlib.sha256(raw).hexdigest()}))
            (root/'thresholds.json').write_text(json.dumps(policy['thresholds']))
            policy['margin']=0;(root/'decision_policy.json').write_text(json.dumps(policy))
            with self.assertRaisesRegex(ValueError,'policy does not match'):prediction_arguments(Path('audio.wav'),root,Path('yamnet'))

    def test_predict_uses_saved_cutoffs_by_default(self):
        with patch('clinical_ears.combined.analyze_combined', return_value={'status':'uncertain'}) as predict, patch('clinical_ears.runtime.emit'):
            self.assertEqual(main(['predict','sample.wav']),0)
        self.assertEqual(predict.call_args.args[0].bundle_dir, selected_model())

    def test_stream_requires_explicit_firmware_format(self):
        with self.assertRaises(SystemExit) as context:
            main(['stream','--url','ws://127.0.0.1:81'])
        self.assertEqual(context.exception.code,2)
