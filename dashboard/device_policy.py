"""Explicit device-test threshold overrides; saved model policies stay auditable."""
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

EXPERTS = ('nonverbal-v1','vocal-expanded-v1','heavy-breathing-v1')


def validate_override(value):
    if value is not None and (type(value) not in (int,float) or not math.isfinite(value) or not 0 <= value <= 1):
        raise ValueError('The class threshold override must be a finite score from 0 to 1')


def describe(policies, override=None, bundle=None):
    validate_override(override)
    applied = {name:dict(thresholds={key:override if override is not None else value for key,value in policy['thresholds'].items()},
                        margin=policy['margin'],silence_dbfs=policy['silence_dbfs']) for name,policy in policies.items()}
    payload = dict(experts=applied,bundle=bundle) if bundle is not None else applied
    digest = hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    profile = dict(id='original' if override is None and bundle is None else digest,sha256=digest,threshold_override=override,
                label='Original saved thresholds' if override is None else f'All class thresholds {override:.3f}',
                experts=applied,experimental=override is not None)
    if bundle is not None:
        profile['bundle'] = bundle
        if override is None:
            profile['label'] = ('Saved weighted-F1 7:3 thresholds' if bundle['model_id']=='combined-augmented-weighted-7-3-v1'
                                else 'Saved per-class thresholds')
    return profile


def device_policy(root, override=None):
    policies={name:json.loads((Path(root)/'models'/name/'decision_policy.json').read_text()) for name in EXPERTS}
    return describe(policies,override)


def apply_device_policy(backend, profile):
    """Apply only the declared cutoffs, retaining each original margin and signal gate."""
    policies={name:dict(thresholds=config.class_thresholds,margin=config.min_margin,silence_dbfs=config.silence_dbfs)
              for name,config in backend.configs.items()}
    binding=profile.get('bundle')
    if binding is not None:
        actual=dict(directory=str(backend.model_dir.relative_to(backend.root)),
                    sha256=backend.bundle_sha256,model_id=backend.bundle['model_id'])
        if actual != binding:
            raise ValueError('Device policy belongs to a different selected bundle')
    expected=describe(policies,profile['threshold_override'],bundle=binding)
    if expected != profile:
        raise ValueError('Device threshold profile does not match the verified model policies')
    if profile['threshold_override'] is not None:
        for name,config in backend.configs.items():
            backend.configs[name]=replace(config,class_thresholds=profile['experts'][name]['thresholds'].copy(),
                                           min_score=profile['threshold_override'])
    return expected
