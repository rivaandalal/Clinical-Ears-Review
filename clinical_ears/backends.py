"""Lazy loading of verified YAMNet event bundles; silence loads no model."""
from pathlib import Path
import contextlib
import json
import os
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def configure_threads(threads):
    if not 1 <= threads <= 4:
        raise ValueError('Use 1-4 threads; one is recommended on the 8GB Mac')
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS', 'VECLIB_MAXIMUM_THREADS']:
        os.environ[name] = str(threads)
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')


def tensorflow(threads):
    configure_threads(threads)
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    return tf


def resample(audio, source_sr, target_sr):
    if source_sr == target_sr:
        return np.asarray(audio, dtype=np.float32)
    from math import gcd
    from scipy.signal import resample_poly
    divisor = gcd(source_sr, target_sr)
    return resample_poly(audio, target_sr // divisor, source_sr // divisor).astype(np.float32)


def verify_artifacts(directory, metadata, required_keys=('model_file', 'labels_file')):
    """Reject mismatched or path-escaping bundles before unpickling/loading."""
    from clinical_ears.artifacts import sha256_file
    root = Path(directory).resolve()
    if not isinstance(metadata, dict):
        raise ValueError('Artifact metadata must be a JSON object')
    for key in required_keys:
        if key not in metadata:
            raise ValueError(f'Missing artifact metadata: {key}')
    names = [metadata[k] for k in ('model_file', 'scaler_file', 'labels_file') if k in metadata]
    hashes = metadata.get('artifact_sha256', {})
    if not isinstance(hashes, dict):
        raise ValueError('artifact_sha256 must map artifact filenames to checksums')
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValueError('Artifact filenames must be nonempty strings')
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or name not in hashes:
            raise ValueError(f'Missing or invalid artifact: {name}')
        if sha256_file(path) != hashes[name]:
            raise ValueError(f'Artifact checksum mismatch: {name}')


class YamnetBackend:
    sample_rate = 16000
    def __init__(self, model_dir=None, threads=1, yamnet_handle=None):
        self.model_dir = Path(model_dir) if model_dir else ROOT / 'models/event-v3'
        self.threads = threads
        self.handle = yamnet_handle or str(ROOT / '.cache/yamnet')
        self.loaded = False
        meta = self.model_dir / 'metadata.json'
        self.metadata = None
        if not meta.is_file():
            raise ValueError('A versioned model metadata.json is required')
        if meta.is_file():
            self.metadata = json.loads(meta.read_text())
            if not isinstance(self.metadata, dict):
                raise ValueError('YAMNet metadata must be a JSON object')
            from clinical_ears.event_features import EMBEDDING_DIM, PREPROCESSING, POOLING, FEATURE_PIPELINE
            expected = {'schema_version': 2, 'status': 'complete',
                        'sample_rate': 16000, 'segment_seconds': 10,
                        'embedding_dim': EMBEDDING_DIM, 'preprocessing': PREPROCESSING,
                        'background_class': 'background', 'pooling': POOLING,
                        'feature_pipeline': FEATURE_PIPELINE}
            for key, value in expected.items():
                if self.metadata.get(key) != value:
                    raise ValueError(f'Incompatible YAMNet metadata: {key}')

    def load(self):
        if self.loaded:
            return
        if self.metadata:
            from clinical_ears.artifacts import sha256_directory
            verify_artifacts(self.model_dir, self.metadata)
            if sha256_directory(self.handle) != self.metadata['backbone_sha256']:
                raise ValueError('YAMNet SavedModel does not match training; pass --yamnet-handle local_saved_model')
            model_path = self.model_dir / self.metadata['model_file']
            self.classes = [str(c) for c in self.metadata['classes']]
            saved_labels = np.load(self.model_dir / self.metadata['labels_file'], allow_pickle=False).tolist()
            if saved_labels != self.classes or 'background' not in self.classes:
                raise ValueError('YAMNet metadata and saved labels do not align')
        with contextlib.redirect_stdout(sys.stderr):
            self.tf = tensorflow(self.threads)
            self.head = self.tf.keras.models.load_model(model_path, compile=False)
            width = self.metadata['embedding_dim']
            if self.head.input_shape[-1] != width or self.head.output_shape[-1] != len(self.classes):
                raise ValueError('YAMNet head and labels are incompatible')
            if Path(self.handle).is_dir():
                self.encoder = self.tf.saved_model.load(self.handle)
            else:
                import tensorflow_hub as hub
                self.encoder = hub.load(self.handle)
        self.loaded = True

    def predict(self, audio, sample_rate):
        self.load()
        from clinical_ears.event_features import prepare_event_audio, pool_event_embeddings
        waveform = prepare_event_audio(audio, sample_rate)
        context_scores, embeddings, _ = self.encoder(self.tf.convert_to_tensor(waveform, dtype=self.tf.float32))
        # Original frozen AudioSet outputs: independent sigmoid activations,
        # never merged with the custom softmax or used as accepted alerts.
        from clinical_ears.context import summarize_pretrained
        self.last_context_scores = summarize_pretrained(context_scores.numpy())
        pooled = pool_event_embeddings(embeddings.numpy())[None, :]
        return self.head(pooled, training=False).numpy()[0], self.classes
