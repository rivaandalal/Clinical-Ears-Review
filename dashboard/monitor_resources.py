"""Coordinate Clinical Ears with the previously running device checkout, when configured."""
import fcntl
import os
from pathlib import Path
from clinical_ears.resources import guard

_lease = None


class ResourceLease:
    def __init__(self, root, name):
        directories = [Path(root) / '.local']
        if os.environ.get('CE_MONITOR_LEGACY_RESOURCE_DIR'):
            directories.append(Path(os.environ['CE_MONITOR_LEGACY_RESOURCE_DIR']))
        self.handles = []
        try:
            for directory in dict.fromkeys(p.resolve() for p in directories):
                directory.mkdir(parents=True, exist_ok=True)
                handle = (directory / name).open('a+')
                self.handles.append(handle)
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except Exception:
            self.close()
            raise RuntimeError('Another Clinical Ears process owns this resource') from None

    def close(self):
        for handle in self.handles:
            handle.close()
        self.handles = []


def claim_inference():
    global _lease
    if _lease is None:
        _lease = ResourceLease(Path(__file__).resolve().parents[1], 'inference.lock')


def capture_lease(root):
    return ResourceLease(root, 'device-capture.lock')
