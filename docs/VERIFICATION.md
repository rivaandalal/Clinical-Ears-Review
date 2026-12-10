# Verification scope

Checks performed for this review distribution on 10 December 2026:

| Check | Result |
| --- | --- |
| Python application regression suite | 253 tests passed |
| JavaScript dashboard/analytics suite | 22 tests passed |
| Selected model integrity | All 16 SHA256-pinned artifacts unchanged |
| Python source syntax | Parsed successfully |
| Public-file screening | No private-key/token patterns or local credential/configuration files included |

Commands, from the repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests
node --test dashboard/analytics.test.cjs dashboard/live/app.test.cjs
```

The regression run used Python 3.12 in an isolated Linux environment with NumPy, SciPy, SoundFile, librosa, pyserial and websockets. It did not install TensorFlow or load the actual neural network. Model-facing tests use controlled substitutes; artifact checks verify the saved files separately. The installation lockfile targets the original application environment and was not reproduced by this lightweight regression run.

No fresh physical-device test, authenticated Firebase write, retraining, detection-accuracy evaluation, or Apple Silicon installation was performed for this publication. Live transport, history, and cloud synchronization logic are covered by software fixtures; these are not evidence of a working connection to any particular device or database.

The application source and module references were renamed together for this distribution. Saved model weights, class order, preprocessing, thresholds and decision policies were preserved. Compatibility artifacts are included where required by the retained regression suite; the public command-line entry point still selects the fixed ambient ensemble.
