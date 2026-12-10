# Setup and file inference

The existing setup workflow targets an Apple Silicon Mac with native Python 3.11 or 3.12. Other platforms require a compatible TensorFlow environment and are not certified by this distribution.

```bash
git clone https://github.com/rivaandalal/Clinical-Ears-Review.git
cd Clinical-Ears-Review
bash scripts/setup_mac.sh
.venv/bin/python scripts/fetch_backbone.py
.venv/bin/python -m clinical_ears doctor
.venv/bin/python -m clinical_ears predict /absolute/path/to/recording.wav --summary
```

Run commands from the repository root. The setup script installs the project environment in `.venv`; it does not install the YAMNet backbone. `fetch_backbone.py` downloads and fingerprint-checks that backbone into `.cache/yamnet`. Network access is required for installation and backbone retrieval. To reuse an existing matching SavedModel, pass `--source /path/to/yamnet` to the backbone script.

Use `--output /path/to/results.jsonl` to retain machine-readable predictions. The selected model is fixed through `models/active.json`; alternate-model and policy overrides are rejected by the public entry point. `analyze` and `combined` use the same selected ensemble.

The `models/event-v3/metadata.json` file supports the backbone fingerprint and archived interface tests; the old event model's weights are not included. Use `python -m clinical_ears` for the selected application, rather than invoking archived runtime modules directly.

For the physical device and cloud history, continue with [the live dashboard guide](LIVE_DASHBOARD.md). No device endpoint or Firebase account is preconfigured in this copy.
