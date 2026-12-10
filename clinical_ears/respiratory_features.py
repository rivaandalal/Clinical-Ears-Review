"""Portable spectral baseline for recorded auscultation, separate from YAMNet.

The same deterministic feature function serves training and prediction. Original
PCM must pass the signal gate BEFORE this function's bandpass/RMS normalization.
SVM outputs are signed margins, not probabilities or diagnostic likelihoods.
"""
from __future__ import annotations

from math import gcd
from pathlib import Path
import zipfile
import numpy as np

FEATURE_PIPELINE = 'respiratory-spectral-4khz-v1'
TARGETS = ('crackle', 'wheeze')
CLASSES = ('normal', 'crackle', 'wheeze', 'both')
SAMPLE_RATE = 4000
MIN_SECONDS = .25
SILENCE_DBFS = -100.
MAX_SECONDS = 60
# Each resolution: 32 mel bands x4 +13 MFCC x2 +32 temporal deltas
# +8 spectral descriptors x4. The final eight statistics describe transients.
FEATURE_DIM = 2 * (32 * 4 + 13 * 2 + 32 + 8 * 4) + 8


class NoUsableRespiratorySignal(ValueError):
    """Input has no usable energy in the fixed auscultation frequency band."""


def _stats(values):
    return np.concatenate((values.mean(axis=1), values.std(axis=1),
                           np.quantile(values, .1, axis=1),
                           np.quantile(values, .9, axis=1)))


def _mel_bank(nfft, bands=32):
    hz_to_mel = lambda f: 2595. * np.log10(1. + f / 700.)
    mel_to_hz = lambda f: 700. * (10. ** (f / 2595.) - 1.)
    edges = mel_to_hz(np.linspace(hz_to_mel(50.), hz_to_mel(1900.), bands + 2))
    freqs = np.fft.rfftfreq(nfft, 1. / SAMPLE_RATE)
    bank = np.maximum(0., np.minimum(
        (freqs[None, :] - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None]),
        (edges[2:, None] - freqs[None, :]) / (edges[2:, None] - edges[1:-1, None])))
    return bank / np.maximum(bank.sum(axis=1, keepdims=True), 1e-12)


def _resolution(x, nperseg, hop, nfft):
    from scipy.fft import dct
    from scipy.signal import stft
    frequencies, _, spectrum = stft(x, fs=SAMPLE_RATE, window='hann',
        nperseg=nperseg, noverlap=nperseg-hop, nfft=nfft,
        boundary='zeros', padded=True)
    power = np.maximum(np.abs(spectrum) ** 2, 1e-12)
    logmel = np.log(np.maximum(np.einsum('ij,jk->ik', _mel_bank(nfft), power, optimize=False), 1e-12))
    cepstra = dct(logmel, type=2, axis=0, norm='ortho')[1:14]
    keep = (frequencies >= 50) & (frequencies <= 1900)
    power, frequencies = power[keep], frequencies[keep]
    total = power.sum(axis=0)
    distribution = power / total
    centroid = (distribution * frequencies[:, None]).sum(axis=0) / 2000.
    spread = np.sqrt((distribution * (frequencies[:, None]/2000. - centroid) ** 2).sum(axis=0))
    flatness = np.exp(np.log(power).mean(axis=0)) / power.mean(axis=0)
    entropy = -(distribution * np.log(np.maximum(distribution, 1e-12))).sum(axis=0) / np.log(len(frequencies))
    rolloff = frequencies[np.argmax(np.cumsum(distribution, axis=0) >= .85, axis=0)] / 2000.
    peak_fraction = distribution.max(axis=0)
    flux = np.r_[0., np.maximum(np.diff(distribution, axis=1), 0.).sum(axis=0)]
    energy = np.log(total)
    descriptors = np.stack((centroid, spread, flatness, entropy, rolloff, peak_fraction, flux, energy))
    return np.concatenate((_stats(logmel), cepstra.mean(axis=1), cepstra.std(axis=1),
                           np.abs(np.diff(logmel, axis=1)).mean(axis=1), _stats(descriptors)))


def extract_features(audio, source_sr):
    """Return one full-cycle vector, with no silent truncation or file access.

    Raise on invalid/silent input. The caller preserves those outcomes separately
    rather than treating unavailable sound as normal respiratory audio.
    """
    from clinical_ears.core import DecisionConfig, inspect_audio
    from scipy.signal import butter, resample_poly, sosfiltfilt
    if isinstance(source_sr, (bool, np.bool_)) or not isinstance(source_sr, (int, np.integer)) or source_sr < SAMPLE_RATE:
        raise ValueError('Respiratory audio requires an integer sample rate of at least 4000 Hz')
    x = np.asarray(audio)
    if x.ndim == 2 and x.shape[1] in (1, 2):
        if not np.issubdtype(x.dtype, np.floating) or not np.isfinite(x).all() or np.any(np.abs(x) > 1.00001):
            raise ValueError('Invalid original PCM')
        for channel in x.T:
            check = inspect_audio(channel, int(source_sr), config=DecisionConfig(silence_dbfs=SILENCE_DBFS))
            if check and check['status'] == 'stream_unavailable':
                raise ValueError('Invalid original PCM: ' + check['reason'])
        x = x.mean(axis=1)
    gate = inspect_audio(x, int(source_sr), config=DecisionConfig(silence_dbfs=SILENCE_DBFS))
    if gate:
        raise ValueError('Input signal gate: ' + gate['reason'])
    duration = len(x) / int(source_sr)
    if not MIN_SECONDS <= duration <= MAX_SECONDS:
        raise ValueError('Respiratory cycle duration must be between .25 and 60 seconds')
    divisor = gcd(int(source_sr), SAMPLE_RATE)
    x = resample_poly(x.astype(np.float64), SAMPLE_RATE // divisor, int(source_sr) // divisor)
    x = sosfiltfilt(butter(4, [60., 1900.], btype='bandpass', fs=SAMPLE_RATE, output='sos'), x)
    scale = np.sqrt(np.mean(x*x))
    if not np.isfinite(scale) or scale <= 1e-12:
        raise NoUsableRespiratorySignal('No usable energy in respiratory frequency band')
    x /= scale
    absolute = np.abs(x)
    diff = np.diff(x)
    extras = np.array([np.mean(x**4), np.quantile(absolute, .9), np.quantile(absolute, .99),
        absolute.max(), np.mean(x[1:] * x[:-1] < 0), np.mean(diff*diff),
        np.quantile(np.abs(diff), .99), np.mean(diff**4)])
    features = np.concatenate((_resolution(x, 128, 32, 256),
                               _resolution(x, 512, 64, 1024), extras)).astype(np.float32)
    if features.shape != (FEATURE_DIM,) or not np.isfinite(features).all():
        raise ValueError('Invalid respiratory feature vector')
    return features


def load_svm(path: str | Path):
    """Load a fixed numeric NPZ schema; never deserialize executable objects."""
    expected = {'schema_version', 'mean', 'scale'}
    for i in range(len(TARGETS)):
        expected.update({f'support_{i}', f'dual_{i}', f'intercept_{i}', f'gamma_{i}'})
    with zipfile.ZipFile(path) as container:
        entries = container.infolist()
        if (len(entries) != len(expected) or len({item.filename for item in entries}) != len(expected)
                or sum(item.file_size for item in entries) > 160 * 1024 * 1024):
            raise ValueError('Respiratory artifact exceeds bounded numeric schema')
    with np.load(path, allow_pickle=False) as package:
        if set(package.files) != expected:
            raise ValueError('Unsupported respiratory SVM artifact schema')
        arrays = {key: package[key].copy() for key in expected}
    if any(a.dtype.kind not in 'fiu' or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('Non-finite or non-numeric respiratory model')
    if arrays['schema_version'].shape != (1,) or arrays['schema_version'][0] != 1:
        raise ValueError('Unsupported respiratory SVM version')
    if arrays['mean'].shape != (FEATURE_DIM,) or arrays['scale'].shape != (FEATURE_DIM,) or np.any(arrays['scale'] <= 0):
        raise ValueError('Respiratory scaler dimension/value mismatch')
    for i in range(len(TARGETS)):
        support, dual = arrays[f'support_{i}'], arrays[f'dual_{i}']
        if support.ndim != 2 or support.shape[1] != FEATURE_DIM or not 0 < len(support) <= 20000 or dual.shape != (len(support),):
            raise ValueError('Respiratory support-vector dimension mismatch')
        if arrays[f'gamma_{i}'].shape != (1,) or arrays[f'gamma_{i}'][0] <= 0 or arrays[f'intercept_{i}'].shape != (1,):
            raise ValueError('Respiratory kernel parameter mismatch')
    return arrays


def svm_margins(features, artifact):
    """Compute exactly the sklearn RBF binary decision functions, in bounded batches."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[1] != FEATURE_DIM or not np.isfinite(x).all():
        raise ValueError('Expected finite respiratory feature matrix')
    x = (x - artifact['mean']) / artifact['scale']
    if not np.isfinite(x).all():
        raise ValueError('Respiratory scaler produced non-finite values')
    from scipy.spatial.distance import cdist
    result = np.empty((len(x), len(TARGETS)), dtype=np.float64)
    for i in range(len(TARGETS)):
        support = artifact[f'support_{i}']
        for start in range(0, len(x), 64):
            batch = x[start:start+64]
            distance = cdist(batch, support, metric='sqeuclidean')
            kernel = np.exp(-float(artifact[f'gamma_{i}'][0]) * distance)
            result[start:start+len(batch), i] = np.einsum('ij,j->i', kernel, artifact[f'dual_{i}'], optimize=False) + artifact[f'intercept_{i}'][0]
    if not np.isfinite(result).all():
        raise ValueError('Respiratory SVM returned non-finite margins')
    return result


def classify_margins(margins, policy):
    """Return present=1, absent=0 or uncertain=-1 separately for both findings."""
    values = np.asarray(margins, dtype=float)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError('Expected two finite respiratory SVM margins')
    if (policy.get('schema_version') != 1 or policy.get('fit_split') != 'policy_val'
            or policy.get('probability_calibrated') is not False or set(policy.get('thresholds', {})) != set(TARGETS)):
        raise ValueError('Invalid respiratory decision policy')
    result = np.full(values.shape, -1, dtype=np.int8)
    for i, target in enumerate(TARGETS):
        cuts = policy['thresholds'][target]
        if set(cuts) != {'positive', 'negative'}:
            raise ValueError('Invalid respiratory decision thresholds')
        positive, negative = cuts['positive'], cuts['negative']
        for cut in (positive, negative):
            if cut is not None and (isinstance(cut, bool) or not isinstance(cut, (int, float)) or not np.isfinite(cut)):
                raise ValueError('Decision cutoffs must be finite numbers or null')
        if positive is not None and negative is not None and negative >= positive:
            raise ValueError('Negative and positive decision cutoffs overlap')
        if negative is not None:
            result[values[:, i] <= negative, i] = 0
        if positive is not None:
            result[values[:, i] >= positive, i] = 1
    return result
