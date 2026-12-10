# Clinical Ears

Clinical Ears is an acoustic-monitoring research prototype. It processes microphone recordings with a frozen YAMNet encoder and trained specialist classifiers, and displays detected sound events in a local dashboard. A configured ESP32 microphone can stream audio to the host; the live service records results locally and synchronizes metadata to the operator's Firebase database.

This is a curated application review distribution. It contains the application source, selected saved model, supporting compatibility artifacts, dashboard, and software tests. It is not the complete development history or training-data archive. Raw recordings, credentials, local device settings, and private verification records are excluded. Publication of this copy does not establish who authored individual components.

## Start here

- [Installation and file inference](docs/SETUP.md)
- [Live device dashboard and Firebase configuration](docs/LIVE_DASHBOARD.md)
- [Verification scope](docs/VERIFICATION.md)
- Application entry point: [`clinical_ears/__main__.py`](clinical_ears/__main__.py)
- Live service: [`dashboard/monitor_live.py`](dashboard/monitor_live.py)
- Selected model and integrity pins: [`models/active.json`](models/active.json)

## What the application does

The selected `combined-augmented-weighted-7-3-v1` ensemble routes cough, sneeze, throat clearing, crying, screaming, snoring, moaning, gasping, and panting labels to their assigned specialists. It preserves the saved decision policies and can retain simultaneous detections. Quiet audio, background, uncertain decisions, and unavailable audio remain distinct. Scores are not calibrated probabilities.

The live monitor groups 16 kHz mono PCM input into complete ten-second packets, then computes the packet result and ten one-second detail predictions. The dashboard displays scores, cutoffs, host receive timestamps, connection status, and synchronization state. A durable local outbox retries Firebase writes and verifies them by reading the stored records back.

This is a research prototype, not a diagnostic or emergency-monitoring system. Software tests do not establish clinical accuracy. Performance depends on the microphone, distance, room noise, and recording population. One-second detail predictions are not physiological event counts or precise onset/offset measurements. Archived respiratory/auscultation modules are retained for compatibility tests; the selected public CLI runs the ambient model.

## Repository layout

| Path | Contents |
| --- | --- |
| `clinical_ears/` | Audio processing, model integrity checks, inference and command-line entry points |
| `dashboard/` | Local web application, device transport, history and Firebase synchronization |
| `models/` | Selected sealed ensemble and compatibility artifacts used by tests |
| `scripts/` | Environment setup, backbone retrieval and device utilities |
| `tests/` | Application regression tests using temporary files, fake models and local transports |
| `licenses/` | Retained third-party and dataset notices |

## Reproducibility and credits

YAMNet is a pretrained Google audio model. The setup script downloads its matching backbone separately and checks the recorded fingerprint. The sixteen selected ensemble artifacts retain their original SHA256 checksums; this distribution does not retrain the model or retune its thresholds. Historical paths embedded in sealed provenance metadata refer to the development archive and may not exist in this distribution.

Dataset notices and source-specific restrictions remain applicable; no raw training audio is redistributed. See `licenses/` and model metadata. No blanket license or new redistribution permission is granted for third-party material by publishing this repository.

The dashboard runs locally and requires configuration. This repository is a source-code link; it is not a hosted executable or publicly running device dashboard.
