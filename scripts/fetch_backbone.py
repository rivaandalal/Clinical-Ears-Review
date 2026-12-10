"""Obtain the official YAMNet v1 backbone and verify its training fingerprint."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from clinical_ears.artifacts import sha256_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='Use an existing local SavedModel instead of downloading')
    parser.add_argument('--output', type=Path, default=ROOT / '.cache/yamnet')
    args = parser.parse_args()
    expected = json.loads((ROOT / 'models/event-v3/metadata.json').read_text())['backbone_sha256']
    if args.output.exists():
        if sha256_directory(args.output) != expected:
            raise ValueError('Existing backbone differs; choose a new --output directory')
        print(f'Existing matching YAMNet verified: {args.output}')
        return
    if args.source:
        source = args.source
    else:
        from clinical_ears.resources import guard
        from clinical_ears.backends import configure_threads
        guard()
        configure_threads(1)
        import tensorflow_hub as hub
        source = Path(hub.resolve('https://tfhub.dev/google/yamnet/1'))
    if sha256_directory(source) != expected:
        raise ValueError('Downloaded/local backbone does not match the reported experiment')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, args.output)
    if sha256_directory(args.output) != expected:
        raise ValueError('Copied backbone failed verification')
    print(f'Matching YAMNet installed: {args.output}')


if __name__ == '__main__':
    main()
