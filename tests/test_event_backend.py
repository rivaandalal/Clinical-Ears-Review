"""V3 feature compatibility checks using fake frameworks, without TensorFlow."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from clinical_ears import backends
from clinical_ears.event_features import EMBEDDING_DIM, FEATURE_PIPELINE, POOLING, PREPROCESSING
from clinical_ears.artifacts import sha256_file
from clinical_ears.artifacts import sha256_directory


class EventBackendTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bundle, self.backbone = self.root / 'bundle', self.root / 'yamnet'
        self.bundle.mkdir()
        self.backbone.mkdir()
        (self.backbone / 'saved_model.pb').write_bytes(b'fake graph')
        (self.backbone / 'variables').mkdir()
        (self.backbone / 'variables' / 'variables.data-00000-of-00001').write_bytes(b'fake weights')
        (self.bundle / 'head.keras').write_bytes(b'fake head')
        np.save(self.bundle / 'classes.npy', np.array(['background', 'cough']), allow_pickle=False)
        self.metadata = dict(schema_version=2, status='complete', feature_pipeline=FEATURE_PIPELINE,
                             sample_rate=16000, segment_seconds=10, embedding_dim=EMBEDDING_DIM,
                             preprocessing=PREPROCESSING, pooling=POOLING, background_class='background',
                             backbone_sha256=sha256_directory(self.backbone), classes=['background', 'cough'],
                             model_file='head.keras', labels_file='classes.npy',
                             artifact_sha256={name: sha256_file(self.bundle / name) for name in ('head.keras', 'classes.npy')})

    def backend(self):
        (self.bundle / 'metadata.json').write_text(json.dumps(self.metadata))
        return backends.YamnetBackend(self.bundle, yamnet_handle=str(self.backbone))

    def test_valid_v3_metadata_is_accepted_without_importing_a_framework(self):
        with patch.object(backends, 'tensorflow', side_effect=AssertionError('No framework needed')) as framework:
            backend = self.backend()
            self.assertFalse(backend.loaded)
            self.assertEqual(backend.metadata['embedding_dim'], 2048)
            framework.assert_not_called()

    def test_v3_rejects_old_feature_width_pooling_and_preprocessing(self):
        original = self.metadata.copy()
        for key, value in [('embedding_dim', 1024), ('pooling', 'mean'),
                           ('preprocessing', 'mono-first-10s-zero-pad-no-normalization')]:
            with self.subTest(key=key), patch.object(backends, 'tensorflow') as framework:
                self.metadata = dict(original, **{key: value})
                with self.assertRaisesRegex(ValueError, 'metadata: ' + key):
                    self.backend()
                framework.assert_not_called()

    def test_loaded_v3_head_must_match_feature_width_and_class_count(self):
        for input_width, output_width in ((1024, 2), (2048, 3)):
            with self.subTest(input_width=input_width, output_width=output_width):
                head = SimpleNamespace(input_shape=(None, input_width), output_shape=(None, output_width))
                backbone_load = Mock()
                framework = SimpleNamespace(keras=SimpleNamespace(models=SimpleNamespace(load_model=lambda *a, **k: head)),
                                            saved_model=SimpleNamespace(load=backbone_load))
                with patch.object(backends, 'tensorflow', return_value=framework), \
                     patch.dict('sys.modules', {'tensorflow_hub': None}):
                    with self.assertRaisesRegex(ValueError, 'head and labels are incompatible'):
                        self.backend().load()
                    backbone_load.assert_not_called()

    def test_matching_v3_head_loads_local_verified_backbone_without_tensorflow_hub(self):
        head = SimpleNamespace(input_shape=(None, 2048), output_shape=(None, 2))
        backbone_load = Mock(return_value='fake encoder')
        framework = SimpleNamespace(keras=SimpleNamespace(models=SimpleNamespace(load_model=lambda *a, **k: head)),
                                    saved_model=SimpleNamespace(load=backbone_load))
        with patch.object(backends, 'tensorflow', return_value=framework), \
             patch.dict('sys.modules', {'tensorflow_hub': None}):
            backend = self.backend()
            backend.load()
        self.assertTrue(backend.loaded)
        self.assertEqual(backend.classes, ['background', 'cough'])
        backbone_load.assert_called_once_with(str(self.backbone))


if __name__ == '__main__':
    unittest.main()
