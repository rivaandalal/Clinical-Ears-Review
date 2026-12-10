"""Reject inconsistent model bundles before importing any model frameworks."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from clinical_ears import backends
from clinical_ears.artifacts import sha256_file
from clinical_ears.artifacts import sha256_directory


class BundleValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bundle = self.root / "bundle"
        self.bundle.mkdir()
        self.backbone = self.root / "yamnet"
        self.backbone.mkdir()
        (self.backbone / "saved_model.pb").write_bytes(b"fake graph, never loaded")
        (self.backbone / "variables").mkdir()
        (self.backbone / "variables" / "variables.data-00000-of-00001").write_bytes(b"fake weights")
        self.checkpoint = self.root / "cnn14.pth"
        self.checkpoint.write_bytes(b"fake checkpoint, never loaded")
        (self.bundle / "head.keras").write_bytes(b"fake head, never loaded")
        (self.bundle / "scaler.pkl").write_bytes(b"fake scaler, never unpickled")
        np.save(self.bundle / "classes.npy", np.asarray(["background", "cough"]), allow_pickle=False)
        self.metadata = {
            "schema_version": 2, "status": "complete",
            "feature_pipeline": "yamnet-16khz-mean-max-v3", "sample_rate": 16000,
            "segment_seconds": 10, "embedding_dim": 2048,
            "preprocessing": "mono-first-10s-native-duration-no-normalization", "pooling": "mean_max",
            "classes": ["background", "cough"], "background_class": "background",
            "backbone_sha256": sha256_directory(self.backbone),
            "model_file": "head.keras", "labels_file": "classes.npy",
            "artifact_sha256": {name: sha256_file(self.bundle / name)
                                for name in ("head.keras", "classes.npy", "scaler.pkl")},
        }
        self.framework = patch.object(backends, "tensorflow", side_effect=AssertionError("Model framework must not load"))
        self.mock_framework = self.framework.start()
        self.addCleanup(self.framework.stop)

    def write_metadata(self, metadata=None):
        (self.bundle / "metadata.json").write_text(json.dumps(self.metadata if metadata is None else metadata))

    def yamnet(self):
        self.write_metadata()
        return backends.YamnetBackend(self.bundle, yamnet_handle=str(self.backbone))


    def assert_no_framework_loaded(self):
        self.mock_framework.assert_not_called()

    def test_valid_bundle_checks_do_not_import_model_frameworks(self):
        backend = self.yamnet()
        backends.verify_artifacts(backend.model_dir, backend.metadata)
        self.assert_no_framework_loaded()

    def test_missing_artifact_is_rejected_before_model_load(self):
        backend = self.yamnet()
        (self.bundle / "head.keras").unlink()
        with self.assertRaisesRegex(ValueError, "artifact"):
            backend.load()
        self.assert_no_framework_loaded()

    def test_modified_model_is_rejected_before_model_load(self):
        backend = self.yamnet()
        (self.bundle / "head.keras").write_bytes(b"different head")
        with self.assertRaisesRegex(ValueError, "checksum"):
            backend.load()
        self.assert_no_framework_loaded()

    def test_missing_hash_is_rejected_before_model_load(self):
        self.metadata["artifact_sha256"].pop("head.keras")
        with self.assertRaisesRegex(ValueError, "artifact"):
            self.yamnet().load()
        self.assert_no_framework_loaded()

    def test_labels_must_match_metadata_even_when_both_files_have_valid_hashes(self):
        self.metadata["classes"] = ["background", "wheeze"]
        with self.assertRaisesRegex(ValueError, "labels"):
            self.yamnet().load()
        self.assert_no_framework_loaded()

    def test_modified_backbone_is_rejected_before_model_load(self):
        backend = self.yamnet()
        (self.backbone / "saved_model.pb").write_bytes(b"different backbone")
        with self.assertRaisesRegex(ValueError, "SavedModel does not match"):
            backend.load()
        self.assert_no_framework_loaded()

    def test_missing_backbone_is_rejected_before_model_load(self):
        backend = self.yamnet()
        (self.backbone / "saved_model.pb").unlink()
        with self.assertRaisesRegex(ValueError, "SavedModel"):
            backend.load()
        self.assert_no_framework_loaded()

    def test_metadata_schema_rejects_incomplete_or_incompatible_yamnet(self):
        original = self.metadata.copy()
        for key, value in (("status", "extracting"), ("sample_rate", 32000),
                           ("pooling", "max"), ("schema_version", 1), ("segment_seconds", 2)):
            with self.subTest(key=key):
                self.metadata = dict(original, **{key: value})
                with self.assertRaisesRegex(ValueError, "metadata"):
                    self.yamnet()
        self.assert_no_framework_loaded()

    def test_empty_or_non_object_metadata_never_falls_back_to_legacy(self):
        for value in ({}, [], "", None):
            with self.subTest(value=value):
                (self.bundle / "metadata.json").write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    backends.YamnetBackend(self.bundle)
        self.assert_no_framework_loaded()

    def test_artifact_path_cannot_escape_the_bundle(self):
        outside = self.root / "outside.keras"
        outside.write_bytes(b"external artifact")
        self.metadata["model_file"] = "../outside.keras"
        self.metadata["artifact_sha256"]["../outside.keras"] = sha256_file(outside)
        with self.assertRaisesRegex(ValueError, "artifact"):
            self.yamnet().load()
        self.assert_no_framework_loaded()

    def test_external_artifact_symlink_is_rejected(self):
        outside = self.root / "outside.keras"
        outside.write_bytes((self.bundle / "head.keras").read_bytes())
        (self.bundle / "head.keras").unlink()
        (self.bundle / "head.keras").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "artifact"):
            self.yamnet().load()
        self.assert_no_framework_loaded()

    def test_missing_metadata_fails_before_model_load(self):
        (self.bundle / "best_classifier_20000101_000000.h5").write_bytes(b"fake legacy head")
        with self.assertRaisesRegex(ValueError, "metadata.json"):
            backends.YamnetBackend(self.bundle).load()
        self.assert_no_framework_loaded()







if __name__ == "__main__":
    unittest.main()
