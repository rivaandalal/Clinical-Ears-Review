"""Run the lightweight local dashboard: python -m dashboard.server."""
import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import threading
from urllib.parse import urlsplit

from dashboard.events import EventStore, normalize_event
from dashboard.firebase import FirebaseClient, FirebaseConfig, FirebaseError
from clinical_ears.selection import selected_model, final_selection, require_selected
from clinical_ears.ambient_scope import EXCLUDED_TARGETS

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent
MAX_UPLOAD = 50 * 1024 * 1024
MAX_DURATION = 300


def capabilities(root, metadata):
    path = Path(root) / "models/capabilities.json"
    if path.exists():
        document = json.loads(path.read_text())
        rows = document.get("capabilities", []) if isinstance(document, dict) else document
        rows = [dict(row) for row in rows if isinstance(row, dict)]
        for row in rows:
            if row.get("class_name") and row["class_name"] not in metadata.get("classes", []):
                row.update(status="not_in_selected_model", method="Unavailable with this selected model")
        return rows
    classes = " ".join(metadata.get("classes", [])).lower()
    requested = [("Coughing", "cough"), ("Sneezing", "sneez"), ("Throat clearing", "throat"),
                 ("Repeated coughing / sneezing", None), ("Choking / gagging", None),
                 ("Panting / audible heavy breathing", "pant"), ("Gasping", "gasp"),
                 ("Groaning / moaning", None), ("Vomiting / retching", None),
                 ("Calls for nurse / doctor / help", None)]
    return [{"label": label, "status": "available_from_selected_model" if token and token in classes else "pending_evidence",
             "method": "Selected acoustic model" if token and token in classes else "Under investigation",
             "limitation": "Research use; review held-out and real-device evidence before interpreting."}
            for label, token in requested] + [
                {"label": "Background sound", "status": "implemented", "method": "Background recognition", "limitation": "Background is distinct from quiet; an unrecognized sound may remain uncertain."},
                {"label": "Quiet / no sound", "status": "implemented", "method": "Signal level gate", "limitation": "Depends on microphone gain and noise floor."}]


class Predictor:
    def __init__(self, root, model_dir, yamnet_dir, activity_monitor=False):
        self.root = root
        self.model_dir = model_dir
        self.yamnet_dir = yamnet_dir
        self.activity_monitor = activity_monitor

    def __call__(self, audio):
        # Inspect headers without importing TensorFlow into the dashboard process.
        import soundfile as sf
        try:
            info = sf.info(audio)
        except Exception:
            raise ValueError("Cannot read this WAV file; export a standard PCM WAV and try again") from None
        if info.format != "WAV" or not 0 < info.duration <= MAX_DURATION or info.channels not in {1, 2}:
            raise ValueError("Use a mono or stereo WAV no longer than 5 minutes")
        command = [sys.executable, "-m", "clinical_ears", "analyze", str(audio),
                   "--model-dir", str(self.model_dir), "--yamnet-dir", str(self.yamnet_dir)]
        if self.activity_monitor:
            command.append("--activity-monitor")
        environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                           MKL_NUM_THREADS="1", TF_NUM_INTRAOP_THREADS="1", TF_NUM_INTEROP_THREADS="1",
                           PYTHONDONTWRITEBYTECODE="1", TF_CPP_MIN_LOG_LEVEL="2")
        try:
            completed = subprocess.run(command, cwd=self.root, env=environment,
                                       capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            raise ValueError("Analysis exceeded ten minutes and was stopped") from None
        if completed.returncode:
            if "memory" in completed.stderr.lower() or "pressure" in completed.stderr.lower():
                raise ValueError("Prediction stopped by the memory guard; check Activity Monitor and the setup guide")
            raise ValueError("Prediction failed; check the model and backbone with the command-line doctor")
        records = []
        for line in completed.stdout.splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and "status" in record:
                if record.get('combined_version') == 1:
                    # Store each accepted candidate; never choose a cross-expert winner.
                    for window in record['windows']:
                        base = dict(status=window['status'], reason=window['reason'],
                                    start_seconds=window['start_seconds'], end_seconds=window['end_seconds'],
                                    model_id=record['model_id'], probability_calibrated=False)
                        detections = window.get('detections', [])
                        if detections:
                            for detection in detections:
                                records.append(dict(base, label=detection['label'], score=detection['score']))
                        else:
                            records.append(base)
                else:
                    records.append(record)
        if not records:
            raise ValueError("The predictor did not produce a result")
        return records


class Dashboard:
    def __init__(self, root, predictor, model_dir, firebase, store=None, stream_log=None):
        self.root = Path(root)
        self.predictor = predictor
        self.model_dir = Path(model_dir)
        self.final_model = final_selection(self.root)
        if self.final_model:
            self.model_dir = require_selected(self.model_dir, self.root)
        self.firebase = firebase
        self.store = store or EventStore(self.root / ".local/dashboard/events.json")
        self.token = secrets.token_urlsafe(32)
        self.predict_lock = threading.Lock()
        self.firebase_lock = threading.Lock()
        self.saved = set()
        self.stream_log = stream_log
        self.speech_status = None
        self.model_choices = {key: self.root / 'models' / name for key,name in
                              [('stable','nonverbal-v1'),('extended','extended-v2')]
                              if (self.root / 'models' / name / 'metadata.json').is_file()}
        self.default_model = next((key for key,path in self.model_choices.items()
                                   if path.resolve()==self.model_dir.resolve()), 'configured')
        if self.default_model=='configured':
            self.model_choices['configured']=self.model_dir
        if self.final_model:
            self.default_model = 'final'
            self.model_choices = {'final': self.model_dir}

    def status(self):
        config = self.firebase.config
        metadata_file = self.model_dir / "metadata.json"
        metadata = json.loads(metadata_file.read_text()) if metadata_file.exists() else {}
        if self.final_model:
            require_selected(self.model_dir, self.root)
            bundle = json.loads((self.model_dir / 'ensemble.json').read_text())
            metadata = {'classes': list(bundle['routes']) + ['background']}
        if self.final_model:
            self.speech_status = {'status': 'disabled', 'reason': 'Clinical Ears uses only the finalized acoustic model'}
        if self.speech_status is None:
            try:
                from clinical_ears.speech import availability
                self.speech_status = availability(self.root / ".cache/vosk-model-small-en-us-0.15",
                                                  self.root / "models/speech_model.json")
            except (ValueError, OSError, KeyError):
                self.speech_status = {"status": "unavailable", "reason": "Speech model setup needs attention"}
        available=[]
        for key,path in self.model_choices.items():
            info=json.loads((path/'metadata.json').read_text()) if (path/'metadata.json').exists() else {}
            if self.final_model:
                info = metadata
            available.append(dict(id=key, model_id=path.name, available=bool(info),
                                  label={'final':'Clinical Ears · Final model · 7:3 cutoffs','stable':'Stable core · V1','extended':'Expanded sounds · V2 experimental'}.get(key,'Configured model'),
                                  description='Finalized archived augmented combined model with locked 7:3 policies.' if self.final_model else 'Nine acoustic labels; core performance regressed. See V2 results.' if key=='extended' else 'Preserved cough, sneeze, throat clearing and background model.',
                                  classes=[c for c in info.get('classes',[]) if c not in EXCLUDED_TARGETS], capabilities=capabilities(self.root,info)))
        return {"available_models":available, "default_model":self.default_model,
                "model": {"id": self.model_dir.name, "available": bool(metadata),
                          "source": " / ".join(self.model_dir.parts[-2:]),
                          "classes": [c for c in metadata.get("classes", []) if c not in EXCLUDED_TARGETS], "scope": "Ambient monitoring; audible panting retained; chest wheeze/crackle excluded.",
                          "probability_calibrated": False},
                "firebase": {"mode": config.mode, "writes_enabled": config.writes,
                             "path": config.path, "connected": None},
                "busy": self.predict_lock.locked(), "csrf_token": self.token,
                "capabilities": capabilities(self.root, metadata),
                "speech": self.speech_status,
                "max_duration_seconds": MAX_DURATION, "max_upload_bytes": MAX_UPLOAD}

    def events(self):
        stream_status = None
        if self.stream_log:
            try:
                stream_status = self.stream_log.import_recent(self.store)
            except (OSError, ValueError):
                stream_status = {"state": "error", "message": "Cannot read the selected local stream log"}
        local = self.store.recent()
        config = self.firebase.config
        result = {"local": local, "firebase": [], "connection": {"mode": config.mode, "state": "disabled"},
                  "updated_at": datetime.now(timezone.utc).isoformat(), "stream_log": stream_status}
        if config.mode == "disabled":
            return result
        try:
            with self.firebase_lock:
                records = self.firebase.recent()
            invalid = 0
            for record in records:
                try:
                    result["firebase"].append(normalize_event(record))
                except ValueError:
                    invalid += 1
            result["firebase"].sort(key=lambda record: record["timestamp"], reverse=True)
            result["connection"].update(state="connected", skipped_invalid_events=invalid)
        except FirebaseError as error:
            result["connection"].update(state="error", message=str(error))
        return result

    def predict(self, raw, device, model_choice=None):
        # Validate device before spending time on inference.
        normalize_event({"status": "uncertain", "reason": "validation"}, device_id=device)
        choice=model_choice or self.default_model
        if choice not in self.model_choices:
            raise ValueError('Choose an available model from the dashboard')
        chosen_dir=self.model_choices[choice]
        predictor=self.predictor
        if chosen_dir.resolve()!=self.model_dir.resolve():
            if not isinstance(self.predictor,Predictor):
                raise ValueError('Alternate model inference is unavailable in this server')
            predictor=Predictor(self.root,chosen_dir,self.predictor.yamnet_dir,self.predictor.activity_monitor)
        if not self.predict_lock.acquire(blocking=False):
            raise RuntimeError("A prediction is already running; wait for it to finish")
        path = None
        try:
            upload_dir = self.root / ".local/dashboard/uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=upload_dir, suffix=".wav", delete=False) as stream:
                path = Path(stream.name)
                stream.write(raw)
            records = predictor(path)
            events = [normalize_event(record, device_id=device, model_id=chosen_dir.name) for record in records]
            for event in events:
                self.store.append(event)
            return events
        finally:
            if path is not None:
                path.unlink(missing_ok=True)
            self.predict_lock.release()

    def publish(self, event_id):
        event = self.store.get(event_id)
        if event is None:
            raise ValueError("Only an existing local prediction can be saved")
        with self.firebase_lock:
            if event_id in self.saved:
                raise ValueError("This event was already saved in this session")
            remote_id = self.firebase.publish(event)
            self.saved.add(event_id)
        return {"saved": True, "event_id": remote_id}


def handler_class(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Do not log uploads, event content, paths, credentials, or device IDs.
            pass

        def _valid_host(self):
            port = self.server.server_port
            return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

        def _reply(self, status, body, content_type="application/json"):
            if content_type == "application/json":
                body = json.dumps(body, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; img-src 'self' data:; media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._valid_host():
                return self._reply(403, {"error": "Open this dashboard using its localhost address"})
            route = urlsplit(self.path).path
            try:
                if route == "/api/status":
                    return self._reply(200, app.status())
                if route == "/api/events":
                    return self._reply(200, app.events())
                assets = {"/": ("index.html", "text/html; charset=utf-8"),
                          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                          "/analytics.js": ("analytics.js", "text/javascript; charset=utf-8"),
                          "/style.css": ("style.css", "text/css; charset=utf-8"),
                          "/fonts/SourceSans3VF-Upright.woff2": ("fonts/SourceSans3VF-Upright.woff2", "font/woff2")}
                if route in assets:
                    name, mime = assets[route]
                    return self._reply(200, (ASSETS / name).read_bytes(), mime)
                return self._reply(404, {"error": "Page not found"})
            except Exception:
                return self._reply(500, {"error": "Dashboard could not load this request; check local configuration"})

        def do_POST(self):
            expected_origins = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
            if (not self._valid_host() or self.headers.get("Origin") not in expected_origins
                    or not secrets.compare_digest(self.headers.get("X-CE-Token", ""), app.token)):
                return self._reply(403, {"error": "Reload the dashboard before trying again"})
            route = urlsplit(self.path).path
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_UPLOAD:
                    return self._reply(413, {"error": "Choose a WAV file smaller than 50 MiB"})
                raw = self.rfile.read(size)
                if len(raw) != size:
                    raise ValueError("Upload was incomplete")
                if route == "/api/predict":
                    return self._reply(200, {"events": app.predict(raw, self.headers.get("X-Device-ID", "LOCAL-TEST"),self.headers.get('X-CE-Model'))})
                if route == "/api/publish":
                    payload = json.loads(raw)
                    return self._reply(200, app.publish(payload.get("event_id")))
                return self._reply(404, {"error": "Endpoint not found"})
            except (ValueError, FirebaseError) as error:
                return self._reply(400, {"error": str(error)})
            except RuntimeError as error:
                return self._reply(409, {"error": str(error)})
            except Exception:
                return self._reply(500, {"error": "The request failed; no raw audio was sent to Firebase"})

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--yamnet-dir", type=Path, default=ROOT / ".cache/yamnet")
    parser.add_argument("--activity-monitor", action="store_true", help="Only while actively watching Activity Monitor")
    parser.add_argument("--enable-firebase-writes", action="store_true", help="Allow explicit saves of local result metadata")
    parser.add_argument("--check-firebase", action="store_true", help="Read-only connection check; displays no event records")
    parser.add_argument("--stream-log", type=Path, help="Read a local .local/*.jsonl stream log (no cloud writes)")
    parser.add_argument("--device-id", default="ESP32", help="Device label for imported stream results")
    args = parser.parse_args(argv)
    try:
        firebase = FirebaseClient(FirebaseConfig.from_environment(args.enable_firebase_writes))
        if args.check_firebase:
            records = firebase.recent(limit=1)
            print(json.dumps({"connected": True, "mode": firebase.config.mode, "has_events": bool(records)}))
            return 0
        model_dir = require_selected(args.model_dir, ROOT) if final_selection(ROOT) else (args.model_dir or selected_model(ROOT)).resolve()
        from dashboard.stream_log import StreamLog
        stream_log = StreamLog(ROOT, args.stream_log, args.device_id) if args.stream_log else None
        app = Dashboard(ROOT, Predictor(ROOT, model_dir, args.yamnet_dir, args.activity_monitor), model_dir, firebase, stream_log=stream_log)
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_class(app))
        server.daemon_threads = True
        print(f"Clinical Ears dashboard: http://127.0.0.1:{server.server_port}", flush=True)
        print(f"Firebase mode: {firebase.config.mode}. Writes: {'enabled' if firebase.config.writes else 'disabled'}.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0
    except (ValueError, OSError, FirebaseError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
