"""Resolve only the finalized Clinical Ears bundle; never load a model at construction."""
import json
from pathlib import Path
from clinical_ears.artifacts import sha256_file
from clinical_ears.combined import read_bundle
from clinical_ears.selection import require_selected,final_selection
from dashboard.device_policy import describe


def device_bundle(root, config):
    root=Path(root).resolve()
    if not final_selection(root):
        raise ValueError('Clinical Ears requires the finalized model selection')
    directory=require_selected(root=root)
    if config.get('class_threshold_override') is not None:
        raise ValueError('Clinical Ears cutoffs are locked; threshold overrides are disabled')
    requested=config.get('combined_bundle',str(directory.relative_to(root)))
    if not isinstance(requested,str) or Path(requested).is_absolute() or '..' in Path(requested).parts:
        raise ValueError('Device bundle must be a relative directory inside models/')
    require_selected(root/requested,root=root)
    pin=sha256_file(directory/'ensemble.json')
    if config.get('combined_bundle_sha256',pin)!=pin:
        raise ValueError('Selected device bundle checksum mismatch')
    bundle=read_bundle(directory,root)
    policies,checksums={},{}
    for expert,spec in bundle['experts'].items():
        path=root/spec['directory'];meta=json.loads((path/'metadata.json').read_text())
        policies[expert]=json.loads((path/'decision_policy.json').read_text())
        for suffix,file in [('weights',meta['model_file']),('metadata','metadata.json'),('policy','decision_policy.json')]:
            checksums[expert+'_'+suffix]=sha256_file(path/file)
    binding=dict(directory=str(directory.relative_to(root)),sha256=pin,model_id=bundle['model_id'])
    policy=describe(policies,None,bundle=binding)
    return dict(model_id=bundle['model_id'],bundle_sha256=pin,directory=binding['directory'],
                model_checksums=checksums,routes=bundle['routes'],policy=policy)
