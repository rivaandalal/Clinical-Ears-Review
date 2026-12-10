"""Frozen YAMNet plus spectral features for a separate auscultation experiment.

Every cycle is processed in bounded native-duration chunks, never truncated.
YAMNet frame embeddings from all chunks are pooled together. Chunk boundaries
introduce backbone padding and are part of this explicit feature contract.
"""
import contextlib
from pathlib import Path
import sys
import zipfile

import numpy as np

from clinical_ears.artifacts import sha256_directory
from clinical_ears.core import DecisionConfig, inspect_audio
from clinical_ears.event_features import (
    prepare_event_audio, pool_event_embeddings, SEGMENT_SECONDS,
)
from clinical_ears.resources import guard
from clinical_ears import respiratory_features as spectral

FEATURE_PIPELINE = 'respiratory-spectral-yamnet-mean-max-v1'
CLASSIFIER = 'linear-two-target-v1'
PREPROCESSING = 'native-cycle-chunks-at-most-10s-no-normalization-global-frame-mean-max'
BACKBONE_SHA256 = '4730c9bde533285dc0b74b8b94c798273b40d91fc746b17f0c9281ac8764d6b8'
SPECTRAL_DIM = spectral.FEATURE_DIM
EMBEDDING_DIM = 2048
FEATURE_DIM = SPECTRAL_DIM + EMBEDDING_DIM
SAMPLE_RATE = 16000
MIN_SECONDS, MAX_SECONDS = spectral.MIN_SECONDS, spectral.MAX_SECONDS
SILENCE_DBFS, TARGETS, CLASSES = spectral.SILENCE_DBFS, spectral.TARGETS, spectral.CLASSES
NoUsableRespiratorySignal = spectral.NoUsableRespiratorySignal


def _original_audio(audio, sample_rate):
    if (isinstance(sample_rate, (bool, np.bool_)) or not isinstance(sample_rate, (int, np.integer))
            or sample_rate < spectral.SAMPLE_RATE):
        raise ValueError('Respiratory audio requires an integer sample rate of at least 4000 Hz')
    values = np.asarray(audio)
    if values.ndim == 1:
        channels = values[:, None]
    elif values.ndim == 2 and values.shape[1] in (1, 2):
        channels = values
    else:
        raise ValueError('Expected mono or stereo respiratory audio')
    checks = [inspect_audio(channel, int(sample_rate), config=DecisionConfig(silence_dbfs=SILENCE_DBFS))
              for channel in channels.T]
    invalid = next((item for item in checks if item and item['status'] == 'stream_unavailable'), None)
    if invalid:
        raise ValueError('Invalid original PCM: ' + invalid['reason'])
    mono = channels.mean(axis=1, dtype=np.float64).astype(np.float32)
    gate = inspect_audio(mono, int(sample_rate), config=DecisionConfig(silence_dbfs=SILENCE_DBFS))
    if gate:
        raise ValueError('Input signal gate: ' + gate['reason'])
    if not MIN_SECONDS <= len(mono) / sample_rate <= MAX_SECONDS:
        raise ValueError('Respiratory cycle duration must be between .25 and 60 seconds')
    return values


class FrozenFeatureExtractor:
    """Lazy, locally verified one-thread backbone; no downloads or learned updates."""
    def __init__(self, yamnet_dir, backbone_sha256=BACKBONE_SHA256, activity_monitor=False):
        if backbone_sha256 != BACKBONE_SHA256:
            raise ValueError('Unsupported respiratory YAMNet backbone fingerprint')
        self.yamnet_dir = Path(yamnet_dir).resolve()
        self.backbone_sha256 = backbone_sha256
        self.activity_monitor = activity_monitor
        self.encoder = self.tf = None

    def _load(self):
        if self.encoder is not None:
            return
        guard(self.activity_monitor)
        if sha256_directory(self.yamnet_dir) != self.backbone_sha256:
            raise ValueError('Respiratory YAMNet backbone checksum mismatch')
        from clinical_ears.backends import tensorflow
        with contextlib.redirect_stdout(sys.stderr):
            self.tf = tensorflow(1)
            self.encoder = self.tf.saved_model.load(str(self.yamnet_dir))

    def embedding_features(self, audio, sample_rate):
        original = _original_audio(audio, sample_rate)
        frames = []
        chunk_samples = int(sample_rate) * SEGMENT_SECONDS
        for start in range(0, len(original), chunk_samples):
            guard(self.activity_monitor)
            waveform = prepare_event_audio(original[start:start + chunk_samples], int(sample_rate))
            self._load()
            with contextlib.redirect_stdout(sys.stderr):
                _, embeddings, _ = self.encoder(self.tf.convert_to_tensor(waveform, dtype=self.tf.float32))
            values = np.asarray(embeddings.numpy())
            if (values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != EMBEDDING_DIM // 2
                    or not np.issubdtype(values.dtype, np.floating) or not np.isfinite(values).all()):
                raise ValueError('Invalid frozen YAMNet embedding frames')
            frames.append(values)
        return pool_event_embeddings(np.concatenate(frames, axis=0))

    def extract_features(self, audio, sample_rate):
        # The original signal passes spectral validation before any backbone load.
        base = spectral.extract_features(audio, sample_rate)
        pooled = self.embedding_features(audio, sample_rate)
        values = np.concatenate((base, pooled)).astype(np.float32)
        if values.shape != (FEATURE_DIM,) or not np.isfinite(values).all():
            raise ValueError('Invalid respiratory fusion feature vector')
        return values

    __call__ = extract_features


def load_linear(path):
    """Read a bounded, numeric-only artifact; never deserialize executable objects."""
    expected = {'schema_version', 'mean', 'scale', 'coef', 'intercept'}
    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
        if (len(entries) != len(expected) or len({entry.filename for entry in entries}) != len(expected)
                or sum(entry.file_size for entry in entries) > 2 * 1024 * 1024):
            raise ValueError('Respiratory linear artifact exceeds its bounded schema')
    with np.load(path, allow_pickle=False) as package:
        if set(package.files) != expected:
            raise ValueError('Unsupported respiratory linear artifact schema')
        arrays = {key: package[key].copy() for key in expected}
    if any(value.dtype.kind not in 'fiu' or not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError('Respiratory linear artifact must contain finite real numeric arrays')
    version = arrays['schema_version']
    if version.shape != (1,) or version.dtype.kind not in 'iu' or version[0] != 1:
        raise ValueError('Unsupported respiratory linear artifact version')
    if (arrays['mean'].shape != (FEATURE_DIM,) or arrays['scale'].shape != (FEATURE_DIM,)
            or np.any(arrays['scale'] <= 0) or arrays['coef'].shape != (len(TARGETS), FEATURE_DIM)
            or arrays['intercept'].shape != (len(TARGETS),)):
        raise ValueError('Respiratory linear artifact dimensions or scales are invalid')
    return arrays


def linear_margins(features, artifact):
    """Two uncalibrated signed linear margins; shared float64 training/runtime math."""
    values = np.asarray(features, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] != FEATURE_DIM or not np.isfinite(values).all():
        raise ValueError('Expected finite respiratory fusion feature matrix')
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        try:
            scaled = (values - artifact['mean']) / artifact['scale']
            # Avoid platform-dependent BLAS dispatch for this tiny linear head.
            margins = np.einsum('nf,tf->nt', scaled, artifact['coef'], optimize=False) + artifact['intercept']
        except FloatingPointError as error:
            raise ValueError('Respiratory linear prediction exceeded the finite range') from error
    if not np.isfinite(margins).all():
        raise ValueError('Respiratory linear prediction returned non-finite margins')
    return margins


classify_margins = spectral.classify_margins
