"""Resolve the explicitly selected checkpoint inside the project."""
import json
from pathlib import Path
from clinical_ears.artifacts import sha256_file

ROOT = Path(__file__).resolve().parents[1]

def selected_model(root=ROOT):
    root = Path(root).resolve()
    config = json.loads((root / 'models/active.json').read_text())
    model = (root / config['directory']).resolve()
    if not model.is_relative_to(root / 'models'):
        raise ValueError('Selected checkpoint must be inside models/')
    if config.get('kind') == 'final_combined':
        expected = root / 'models/combined-augmented-weighted-7-3-v1'
        if model != expected.resolve() or len(config.get('artifact_sha256', {})) != 16:
            raise ValueError('Invalid finalized model selection')
        for relative, digest in config['artifact_sha256'].items():
            artifact = (root / relative).resolve()
            if not artifact.is_relative_to(model) or sha256_file(artifact) != digest:
                raise ValueError('Finalized model artifact changed: ' + relative)
        return model
    if sha256_file(model / 'metadata.json') != config['metadata_sha256']:
        raise ValueError('Selected checkpoint metadata changed')
    return model


def final_selection(root=ROOT):
    """Historical fixtures may use the old schema; Clinical Ears always selects its sealed bundle."""
    path = Path(root) / 'models/active.json'
    return path.is_file() and json.loads(path.read_text()).get('kind') == 'final_combined'


def require_selected(requested=None, root=ROOT):
    model = selected_model(root)
    if requested is not None and Path(requested).resolve() != model:
        raise ValueError('Clinical Ears is locked to combined-augmented-weighted-7-3-v1; alternate models are disabled')
    return model
