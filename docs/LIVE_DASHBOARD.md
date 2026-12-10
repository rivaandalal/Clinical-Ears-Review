# Live device dashboard

Complete [setup](SETUP.md) first. The live service needs a compatible ESP32 microphone stream and the operator's own Firebase Realtime Database and credentials. This repository does not include firmware or configure hardware automatically.

Install the optional cloud authentication dependencies:

```bash
.venv/bin/python -m pip install -r requirements-dashboard.txt
```

Create `.local/monitor-device/config.json` using your device's actual endpoint and your own database URL. This illustrative configuration is deliberately inactive until the audio format has been checked:

```json
{
  "device_id": "my-esp32-microphone",
  "transport": "websocket",
  "endpoint": "ws://DEVICE_IP:PORT/PATH",
  "sample_rate": 16000,
  "format": "s16le_mono_raw",
  "format_verified": false,
  "inference_paused": true,
  "database_url": "https://YOUR_DATABASE.firebasedatabase.app"
}
```

Use the actual WebSocket port and path supplied by your firmware. Verify that frames contain raw signed 16-bit little-endian mono PCM at 16 kHz; only then set `format_verified` to `true` and `inference_paused` to `false`. Configure Google Application Default Credentials with access to your database outside the repository. Do not commit credentials or device configuration. The launcher uses `$HOME/.config/clinical-ears-gcloud` unless `CLOUDSDK_CONFIG` is already set; credentials must match the environment used to start it.

```bash
bash scripts/start_monitor.sh
```

Open `http://127.0.0.1:8765/` on that computer. `python -m clinical_ears dashboard --start` starts the same service. A custom configuration can be selected with `--config /path/to/config.json`. Use **Stop** to stop capture and inference, or Control-C to close the service. The server binds to the local loopback interface; this URL is not a public application link.

## Audio and history

The monitor waits for 160,000 samples before running inference. Ten-second packets do not overlap; incomplete packets at gaps and disconnects are discarded and logged. Each complete packet retains its native ten-second result and ten separately computed one-second results. These details use the unchanged model and policies, but do not establish independent one-second detection accuracy.

Records retain stable event identifiers, model and policy checksums, sample offsets, host receive timestamps and cloud verification status. The firmware clock is not synchronized to the host, so displayed timestamps are host observations. Estimated durations count accepted detail blocks and are not exact physiological event durations.

Firebase writes target `clinical_ears_v2/device_validation` in your configured database. Only sanitized metadata is published. A durable SQLite outbox retries writes using stable keys and verifies publication through a matching Firebase read. Pending results remain visibly distinct from verified cloud results. Local history is bounded; cloud history is retained. **Export history** exports the retained local records.

## Physical test checklist

1. Confirm the correct microphone and verified PCM settings, then start the monitor.
2. Observe a complete ten-second recording and its one-second detail cells.
3. Confirm the record changes from pending to cloud-verified, and inspect the matching record in your database.
4. Disconnect/reconnect the microphone and confirm gaps remain visible without fabricated classifications.
5. Save the history export and separately annotate the actual sound and recording conditions when measuring detection accuracy.

Successful synchronization confirms the data path, not label correctness. Device testing and Firebase access must be performed using your own hardware and account.
