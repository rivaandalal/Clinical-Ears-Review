"""Streaming fingerprints shared by training, packaging and inference."""
import hashlib
from pathlib import Path

def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_directory(directory):
    """Fingerprint a local SavedModel; shared with metadata-aware inference."""
    root = Path(directory).resolve()
    if not (root / "saved_model.pb").is_file() or not (root / "variables").is_dir():
        raise ValueError("--yamnet-dir must be an existing local YAMNet SavedModel with variables.")
    digest = hashlib.sha256()
    candidates = [root / "saved_model.pb"]
    for name in ("variables", "assets"):
        folder = root / name
        if folder.is_dir():
            candidates.extend(path for path in folder.rglob("*") if path.is_file())
    for path in sorted(candidates, key=lambda p: p.relative_to(root).as_posix()):
        if not path.resolve().is_relative_to(root):
            raise ValueError("SavedModel contains an external symlink.")
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(sha256_file(path).encode() + b"\n")
    return digest.hexdigest()
