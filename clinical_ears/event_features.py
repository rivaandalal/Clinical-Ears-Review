"""Shared native-duration YAMNet features for training and inference.

Mean pooling retains context; max pooling retains a short event's strongest
frame activations. Use only with a classifier trained for this pipeline.
"""

from math import gcd

import numpy as np


FEATURE_PIPELINE = "yamnet-16khz-mean-max-v3"
PREPROCESSING = "mono-first-10s-native-duration-no-normalization"
POOLING = "mean_max"
EMBEDDING_DIM = 2048
SAMPLE_RATE = 16000
SEGMENT_SECONDS = 10


def prepare_event_audio(audio, source_sr):
    """Validate float PCM and return at most ten seconds at 16 kHz.

Keep input gain and duration without padding. Accept mono or frame-major
mono/stereo; callers must convert integer PCM using its original full scale.
YAMNet handles its minimum frame length internally.
"""
    if (isinstance(source_sr, (bool, np.bool_))
            or not isinstance(source_sr, (int, np.integer)) or source_sr <= 0):
        raise ValueError("source_sr must be a positive integer")
    samples = np.asarray(audio)
    if (samples.ndim not in (1, 2) or not samples.size
            or (samples.ndim == 2 and samples.shape[1] not in (1, 2))):
        raise ValueError("Expected nonempty mono or frame-major stereo audio")
    if not np.issubdtype(samples.dtype, np.floating):
        raise ValueError("Audio must be floating-point PCM in [-1, 1]")
    if not np.isfinite(samples).all():
        raise ValueError("Audio samples must be finite")
    if np.any(np.abs(samples) > 1):
        raise ValueError("Audio samples must be in [-1, 1]")
    # Validate the tail as well: cropping must not conceal a corrupt recording.
    samples = samples[:int(source_sr) * SEGMENT_SECONDS]
    if samples.ndim == 2:
        samples = samples.mean(axis=1, dtype=np.float64)
    samples = samples.astype(np.float32, copy=True)
    if source_sr != SAMPLE_RATE:
        from scipy.signal import resample_poly

        divisor = gcd(int(source_sr), SAMPLE_RATE)
        samples = resample_poly(
            samples, SAMPLE_RATE // divisor, int(source_sr) // divisor
        ).astype(np.float32)
    samples = samples[:SAMPLE_RATE * SEGMENT_SECONDS]
    # Resampling can overshoot slightly; do not clip or normalize valid input.
    if not np.isfinite(samples).all():
        raise ValueError("Resampling produced non-finite samples")
    return samples


def pool_event_embeddings(frames):
    """Return mean then maximum for finite, nonempty 1024-wide YAMNet frames."""
    values = np.asarray(frames)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != EMBEDDING_DIM // 2:
        raise ValueError("Expected nonempty YAMNet frames with shape (frames, 1024)")
    if not np.issubdtype(values.dtype, np.floating) or not np.isfinite(values).all():
        raise ValueError("YAMNet embeddings must be finite floating-point values")
    pooled = np.concatenate((values.mean(axis=0, dtype=np.float64), values.max(axis=0)))
    if not np.isfinite(pooled).all() or np.any(np.abs(pooled) > np.finfo(np.float32).max):
        raise ValueError("Pooled embeddings exceed the finite float32 range")
    return pooled.astype(np.float32)
