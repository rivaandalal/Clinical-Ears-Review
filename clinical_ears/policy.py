"""Load a checksum-bound decision policy without loading TensorFlow."""
import json
import hashlib
from pathlib import Path

def prediction_arguments(audio,model_dir,yamnet_dir):
    metadata=json.loads((model_dir/'metadata.json').read_text())
    policy_file=model_dir/'decision_policy.json'
    if hashlib.sha256(policy_file.read_bytes()).hexdigest()!=metadata.get('decision_policy_sha256'):
        raise ValueError('Decision policy does not match the trained model')
    policy=json.loads(policy_file.read_text())
    threshold_file=model_dir/'thresholds.json'
    if json.loads(threshold_file.read_text())!=policy['thresholds']:
        raise ValueError('Thresholds do not match the locked validation policy')
    if policy['fit_split']!='val' or policy['test_used_for_selection']:
        raise ValueError('Expected a validation-only decision policy')
    return ['predict',str(audio),'--model-dir',str(model_dir),'--yamnet-handle',str(yamnet_dir),
            '--thresholds',str(threshold_file),'--margin',str(policy['margin']),
            '--silence-dbfs',str(policy['silence_dbfs']),'--threads','1']
