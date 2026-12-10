"""Model-independent signal checks, honest abstention, and continuous PCM windows."""
from dataclasses import dataclass, field
import math
import numpy as np


@dataclass(frozen=True)
class DecisionConfig:
    silence_dbfs: float = -55.0
    min_score: float = 0.65
    min_margin: float = 0.15
    class_thresholds: dict = field(default_factory=dict)

    def __post_init__(self):
        if not math.isfinite(self.silence_dbfs) or not -120 <= self.silence_dbfs <= 0:
            raise ValueError('silence_dbfs must be between -120 and 0')
        for value in [self.min_score, self.min_margin, *self.class_thresholds.values()]:
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Score thresholds and margin must be between 0 and 1')


def result(status, reason, **fields):
    return dict(status=status, reason=reason, label=None, scores={},
                probability_calibrated=False, **fields)


def inspect_audio(audio, sample_rate, live=False, config=None):
    """Return an input/silence decision or None when classification is appropriate.

    Float mono samples must retain original gain in [-1,1]. Use max 20ms frame
    RMS so a short cough in a long quiet window is not averaged into silence.
    Live constant PCM is a sensor-health problem; a zero-filled file is silence.
    """
    config = config or DecisionConfig()
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError('sample_rate must be a positive integer')
    x = np.asarray(audio)
    if x.ndim != 1 or not x.size:
        return result('stream_unavailable', 'empty_or_non_mono_audio')
    if not np.issubdtype(x.dtype, np.floating) or not np.isfinite(x).all():
        return result('stream_unavailable', 'invalid_samples')
    if np.max(np.abs(x)) > 1.00001:
        return result('stream_unavailable', 'samples_out_of_range')
    if np.mean(np.abs(x) >= .999) > .05:
        return result('stream_unavailable', 'excessive_clipping')
    if np.ptp(x) == 0:
        if live or abs(float(x[0])) > 0.001:
            return result('stream_unavailable', 'constant_pcm_check_microphone')
        return result('no_target_detected', 'silence', max_frame_dbfs=-120.0)
    # DC offset can signal an incorrect bit shift or microphone configuration.
    if abs(float(np.mean(x))) > .1:
        return result('stream_unavailable', 'large_dc_offset')
    x = x.astype(np.float64) - np.mean(x)
    width = max(1, int(sample_rate * .02))
    powers = [np.mean(x[i:i+width] ** 2) for i in range(0, x.size, width)]
    dbfs = max(-120., 10 * math.log10(max(max(powers), 1e-12)))
    if dbfs < config.silence_dbfs:
        return result('no_target_detected', 'silence', max_frame_dbfs=dbfs)
    return None


def decide_scores(scores, classes, config=None):
    """Abstain without increasing or renormalizing a softmax model's scores."""
    config = config or DecisionConfig()
    p = np.asarray(scores, dtype=float)
    labels = [str(c) for c in classes]
    if p.ndim != 1 or len(p) != len(labels) or len(p) < 2 or len(set(labels)) != len(labels):
        raise ValueError('Model output and unique class labels must align')
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1) or not np.isclose(p.sum(), 1., atol=.001):
        raise ValueError('Expected finite softmax scores that sum to one')
    order = np.argsort(p)
    best = int(order[-1])
    top, margin = float(p[best]), float(p[best] - p[order[-2]])
    label = labels[best]
    threshold = config.class_thresholds.get(label, config.min_score)
    info = dict(status='uncertain', reason='low_score_or_ambiguous', label=None,
                candidate=label, score=top, margin=margin,
                scores=dict(zip(labels, map(float, p))), probability_calibrated=False)
    if top >= threshold and margin >= config.min_margin:
        if label.lower() in {'background', 'silence', 'no_target', 'no_target_detected'}:
            info.update(status='no_target_detected', reason='trained_background_class')
        else:
            info.update(status='target_detected', reason='score_and_margin_passed', label=label)
    return info


class PCMWindowBuffer:
    """Bounded little-endian PCM16 accumulator; retains overlap and packet tails.

    Oversized pushes raise rather than silently discard audio. Caller must report
    the discontinuity and reset before accepting subsequent bytes.
    """
    def __init__(self, sample_rate, window_seconds, hop_seconds, max_seconds=30):
        if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0 or not all(math.isfinite(v) for v in (window_seconds, hop_seconds, max_seconds)) or not 0 < hop_seconds <= window_seconds <= max_seconds:
            raise ValueError('Require 0 < hop <= window <= max_seconds and positive rate')
        self.sample_rate = int(sample_rate)
        self.window = int(round(sample_rate * window_seconds))
        self.hop = int(round(sample_rate * hop_seconds))
        self.limit = int(round(sample_rate * max_seconds))
        if not self.window or not self.hop:
            raise ValueError('Window/hop must contain at least one sample')
        self.reset()

    def reset(self):
        self.pending = b''
        self.samples = np.empty(0, dtype=np.float32)
        self.start = 0

    def push(self, data):
        if not isinstance(data, bytes):
            raise ValueError('Expected binary PCM16 bytes')
        raw = self.pending + data
        if len(raw) // 2 + len(self.samples) > self.limit:
            raise BufferError('Audio backlog exceeds buffer capacity')
        even = len(raw) - len(raw) % 2
        self.pending = raw[even:]
        samples = np.frombuffer(raw[:even], dtype='<i2').astype(np.float32) / 32768.
        self.samples = np.concatenate((self.samples, samples))
        windows = []
        while len(self.samples) >= self.window:
            windows.append((self.start, self.samples[:self.window].copy()))
            self.samples = self.samples[self.hop:].copy()
            self.start += self.hop
        return windows
