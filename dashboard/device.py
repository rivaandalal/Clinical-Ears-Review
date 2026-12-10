"""Local supervised device monitor. Run with scripts/start_monitor.sh."""
from __future__ import annotations
import asyncio
from collections import deque
from datetime import datetime, timezone
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import threading
import time
import uuid
import wave

from dashboard.device_store import Outbox, OutboxFull, utcnow
from dashboard.device_tally import TallyStore
from dashboard.device_policy import apply_device_policy
from dashboard.device_bundle import device_bundle
from dashboard.device_primary import primary_decision
from dashboard.monitor_timeline import analyze_packet
from dashboard.monitor_records import normalize_event
from dashboard.monitor_cloud import FirebaseClient, FirebaseConfig, FirebaseError

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / '.local/monitor-device'


class Lease:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open('a+')
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.file.close()
            raise RuntimeError('Another capture or inference process owns this resource') from None

    def close(self):
        self.file.close()


def worker(incoming, outgoing, stop, policy=None):
    """The only ML process; same frozen backend and one thread for all heads."""
    try:
        from dashboard.monitor_resources import claim_inference, guard
        claim_inference()
        from clinical_ears.combined import CombinedBackend
        binding = policy.get('bundle') if policy else None
        if not binding or policy.get('threshold_override') is not None:
            raise ValueError('Clinical Ears requires its finalized model and saved cutoffs')
        from clinical_ears.selection import require_selected
        directory = require_selected(ROOT/binding['directory'])
        backend = CombinedBackend(directory, root=ROOT)
        expected_bundle = binding['sha256']
        if backend.bundle_sha256 != expected_bundle:
            raise ValueError('The selected combined model manifest changed')
        if policy is not None:
            apply_device_policy(backend, policy)
        guard()
        backend.load()
        guard()
        outgoing.put(('ready', policy['id'] if policy else None))
        while not stop.is_set():
            try:
                job = incoming.get(timeout=.25)
            except queue.Empty:
                continue
            guard()
            import numpy as np
            started = time.monotonic()
            record, pcm = job
            if (policy and record.get('decision_policy_id') != policy['id']) or record.get('bundle_sha256') != expected_bundle:
                raise ValueError('Audio window belongs to a different threshold configuration')
            record['queue_delay_seconds'] = max(0, time.time() - datetime.fromisoformat(record['host_receive_end']).timestamp())
            if len(pcm) != 320000 or record['sample_rate'] != 16000:
                raise ValueError('Clinical Ears requires one complete ten-second PCM packet')
            raw = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768
            if np.ptp(raw) == 0:
                from clinical_ears.core import result
                decision = backend._early(result('stream_unavailable', 'constant_pcm_check_microphone'))
            else:
                decision = backend.classify(raw, record['sample_rate'])
            guard()
            record.update({k: v for k, v in decision.items() if k != 'experts'})
            record.update(primary_decision(decision))
            record.update(analyze_packet(raw, record['sample_rate'], decision, backend, guard, record.pop('_split_receive_times', [])))
            record['specialist_results'] = [dict(model_id=k, **v) for k, v in decision['experts'].items()]
            record['inference_seconds'] = time.monotonic() - started
            record['timestamp'] = utcnow()
            # Clip classifications do not establish individual event/region counts.
            record['observation_coverage'] = [] if decision['status'] == 'stream_unavailable' else [
                {'start_seconds': record['segment_offset_start'], 'end_seconds': record['segment_offset_end']}]
            outgoing.put(('result', record), timeout=2)
    except Exception as error:
        message = str(error)[:500]
        resource_error = isinstance(error, RuntimeError) and message.startswith('Memory pressure ')
        outgoing.put(('resource_error' if resource_error else 'error',
                      {'type': type(error).__name__, 'message': message}), timeout=2)


class Monitor:
    def __init__(self, config, firebase, path=DATA, classifier_process=worker):
        self.config, self.firebase, self.path = config, firebase, Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.store = Outbox(self.path / 'outbox.sqlite3')
        self.hop_seconds = config.get('hop_seconds',10)
        if type(self.hop_seconds) is not int or self.hop_seconds != 10:
            raise ValueError('Clinical Ears uses complete, non-overlapping 10-second recordings')
        self.selection = device_bundle(ROOT, config)
        self.policy = self.selection['policy']
        self.tally = TallyStore(self.path / 'tallies.sqlite3', self.selection['bundle_sha256'],
                               policy_id=self.policy['id'], routes=self.selection['routes'])
        self.lock = threading.RLock()
        self.shutdown = threading.Event()
        self.active = threading.Event()
        self.state = dict(device='not_started', inference='stopped', firebase='not_checked',
                          message='Start a supervised validation session.', last_capture=None,
                          last_verified=None, last_inference=None, session_id=None, segment_id=None,
                          recording=False, acquired_seconds=0, analyzed_seconds=0, applied_policy_id=None,
                          dropped_windows=0, gap_count=0, receive_offset_seconds=0,
                          last_delay_seconds=None, memory_pressure='not_checked')
        self.target = classifier_process
        self.process = None
        self.capture_thread = None
        self.consumer_thread = None
        self.recording = None
        self.recording_frames = 0
        self.pending = {}
        self.coverage = {}
        self.record_files = []
        self.publisher = threading.Thread(target=self._publish_loop, daemon=True)
        self.publisher.start()

    def update(self, **values):
        with self.lock:
            self.state.update(values)

    def snapshot(self):
        with self.lock:
            state = dict(self.state, running=self.active.is_set(), stoppable=self.process is not None, backlog_windows=len(self.pending))
        recordings = sorted((self.path/'recordings').glob('*.wav'), key=lambda p: p.stat().st_mtime, reverse=True)[:50]
        return dict(state, recordings=[p.name for p in recordings], publication_counts=self.store.counts(), model_id=self.selection['model_id'],
                    bundle_sha256=self.selection['bundle_sha256'], model_checksums=self.selection['model_checksums'], decision_policy=self.policy,
                    routes=self.selection['routes'],
                    device_id=self.config.get('device_id', 'ESP32-D0CF1326663C'),
                    endpoint=self.config.get('endpoint'), transport=self.config.get('transport', 'websocket'), format_verified=self.config.get('format_verified', False),
                    inference_paused=bool(self.config.get('inference_paused')),
                    start_allowed=bool(self.config.get('format_verified')) and not self.config.get('inference_paused', False),
                    firebase_path=self.firebase.config.path, firebase_mode=self.firebase.config.mode,
                    window_seconds=10, hop_seconds=self.hop_seconds, refresh_seconds=1, simple_monitor=bool(self.config.get("simple_monitor")),
                    timing=('USB packet sequence and nominal sample counters; physical capture time is not synchronized to the Mac.' if self.config.get('transport')=='usb_serial' else 'Host receive times only; device timestamps and sequence numbers are absent. Continuity is unverified.'),
                    storage='Unsent metadata: 2000 records / 64 MiB. Verified history: 500. Local audio: 20 MiB; recordings max 30 seconds. Local tally evidence: 2000 trials / 64 MiB.')

    def base_record(self, kind, status, reason, **extra):
        return dict(event_id=uuid.uuid4().hex, timestamp=utcnow(),
                    device_id=self.config.get('device_id', 'ESP32-D0CF1326663C'), model_id=self.selection['model_id'],
                    session_id=self.state['session_id'], segment_id=self.state['segment_id'],
                    record_kind=kind, status=status, reason=reason, bundle_sha256=self.selection['bundle_sha256'],
                    decision_policy_id=self.policy['id'], class_threshold_override=self.policy['threshold_override'],
                    model_checksums=self.selection['model_checksums'],
                    timing_basis=('device_sample_counter_and_host_receive' if self.config.get('transport')=='usb_serial' else 'host_receive'), continuity_verified=False, **extra)

    def persist(self, record):
        try:
            with self.tally.lock:
                saved = self.store.append(record)
                self.tally.observe(saved)
                return saved
        except Exception as error:
            self.active.clear()
            self.update(device='storage_stop', inference='stopping', message='Local metadata could not be saved; capture stopped. ' + type(error).__name__)
            if hasattr(self, 'process_stop'):
                self.process_stop.set()
            return None

    def start(self):
        with self.lock:
            if self.active.is_set() or self.process is not None:
                raise RuntimeError('A validation session is already running or stopping')
            if self.config.get('inference_paused'):
                self.state.update(device='paused_for_training', inference='paused',
                                  message='Device testing is paused until V3 training finishes. No capture or model worker is running.')
                raise RuntimeError(self.state['message'])
            if not self.config.get('format_verified') or not self.config.get('endpoint'):
                self.state.update(device='setup_required', message='Device endpoint and audible audio format must be verified before starting.')
                raise ValueError(self.state['message'])
            if self.config.get('sample_rate') != 16000 or self.config.get('format') != 's16le_mono_raw':
                raise ValueError('This verified adapter requires raw signed little-endian PCM16 mono at 16 kHz')
            if self.config.get('transport') == 'usb_serial':
                if not self.config.get('usb_serial_number'):
                    raise ValueError('Select the identified Clinical Ears USB serial number')
            else:
                from scripts.record_esp32 import safe_endpoint
                from urllib.parse import urlsplit
                endpoint = urlsplit(self.config['endpoint'])
                if endpoint.scheme != 'ws' or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment:
                    raise ValueError('Use the verified local WebSocket endpoint without credentials')
                if safe_endpoint(self.config['endpoint']) != self.config['endpoint']:
                    raise ValueError('Invalid device endpoint')
            if sum(v for k,v in self.store.counts().items() if k!='verified') >= 1990:
                raise ValueError('Pending publication queue is nearly full; restore Firebase before starting')
            from clinical_ears.resources import guard
            guard()
            from dashboard.monitor_resources import capture_lease
            self.capture_lease = capture_lease(ROOT)
            self.state.update(session_id=uuid.uuid4().hex, segment_id=None, device='waiting', inference='starting',
                              message='Waiting for the verified device.', acquired_seconds=0, analyzed_seconds=0,
                              dropped_windows=0, gap_count=0, receive_offset_seconds=0, applied_policy_id=None)
            self.pending.clear()
            self.coverage.clear()
            self.active.set()
            ctx = mp.get_context('spawn')
            self.incoming, self.outgoing, self.process_stop = ctx.Queue(4), ctx.Queue(8), ctx.Event()
            self.process = ctx.Process(target=self.target, args=(self.incoming, self.outgoing, self.process_stop, self.policy), daemon=True)
            self.process.start()
            self.consumer_thread = threading.Thread(target=self._consume, daemon=True)
            self.consumer_thread.start()
            self.capture_thread = threading.Thread(target=lambda: asyncio.run(self._capture()), daemon=True)
            self.capture_thread.start()
        return self.snapshot()

    def stop(self):
        self.active.clear()
        self.tally.interrupt('Capture stopped before this trial completed')
        if self.process:
            self.process_stop.set()
        if self.capture_thread:
            self.capture_thread.join(timeout=7)
        if self.process:
            self.process.join(timeout=3)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=3)
            if self.consumer_thread:
                self.consumer_thread.join(timeout=2)
            if self.pending:
                self.persist(self.base_record('gap', 'stream_unavailable', 'stopped_with_unprocessed_windows',
                                              unprocessed_seconds=sum(self.pending.values())))
            self.pending.clear()
            self.process = None
            self.capture_lease.close()
            self.incoming.cancel_join_thread()
            self.outgoing.cancel_join_thread()
            self.incoming.close()
            self.outgoing.close()
            self.persist(self.base_record('lifecycle', 'monitoring_stopped', 'user_or_resource_stop'))
        self.stop_recording()
        self.update(device='stopped', inference='stopped', message='Capture and inference stopped. Pending cloud records remain durable.')
        return self.snapshot()

    def _consume(self):
        last_pressure = 0
        try:
            while self.active.is_set() or (self.process and self.process.is_alive()):
                if time.monotonic() - last_pressure >= 2:
                    from scripts.check_memory import memory_snapshot
                    pressure = memory_snapshot()['pressure']
                    self.update(memory_pressure=pressure)
                    last_pressure = time.monotonic()
                    if pressure != 'normal':
                        self.active.clear()
                        self.process_stop.set()
                        self.process.terminate()
                        self.persist(self.base_record('gap', 'resource_stop', 'memory_pressure_' + pressure))
                        self.update(device='resource_stop', inference='resource_stop', message='Memory guard stopped capture and inference: ' + pressure)
                        break
                try:
                    kind, value = self.outgoing.get(timeout=.3)
                except queue.Empty:
                    if self.active.is_set() and not self.process.is_alive():
                        self.active.clear()
                        self.update(inference='failed', message='Inference worker exited; acquisition stopped.')
                    continue
                if kind == 'ready':
                    self.update(inference='waiting_for_audio', applied_policy_id=value)
                elif kind in ('error', 'resource_error'):
                    self.active.clear()
                    self.process_stop.set()
                    resource_error = kind == 'resource_error'
                    self.persist(self.base_record('gap', 'resource_stop' if resource_error else 'stream_unavailable',
                                                  'worker_memory_guard_stop' if resource_error else 'inference_worker_failed'))
                    detail = (value['type'] + ': ' + value['message']) if isinstance(value, dict) else str(value)
                    self.update(inference='resource_stop' if resource_error else 'failed',
                                device='resource_stop' if resource_error else 'stopped',
                                message='Inference stopped: ' + detail)
                    break
                elif kind == 'result':
                    with self.lock:
                        self.pending.pop(value['event_id'], None)
                    saved = self.persist(value)
                    if sum(v for k,v in self.store.counts().items() if k!='verified') >= 1990:
                        self.active.clear()
                        self.process_stop.set()
                        self.update(device='outbox_limit', inference='stopping', message='Outbox nearly full; acquisition stopped without evicting pending records.')
                    if saved:
                        segment = saved['segment_id']
                        if segment not in self.coverage and len(self.coverage) >= 1000:
                            self.active.clear()
                            self.process_stop.set()
                            self.update(device='session_limit', message='1000 segments reached; end this session and begin a new one.')
                            break
                        intervals = self.coverage.setdefault(segment, [])
                        for interval in saved.get('observation_coverage', []):
                            start, end = interval['start_seconds'], interval['end_seconds']
                            if intervals and start <= intervals[-1][1]:
                                intervals[-1][1] = max(end, intervals[-1][1])
                            else:
                                intervals.append([start, end])
                        if len(intervals) >= 10000:
                            self.active.clear()
                            self.process_stop.set()
                            self.update(device='session_limit', message='Coverage interval limit reached; end this session and begin a new one.')
                        self.update(inference='monitoring', last_inference=utcnow(),
                                    analyzed_seconds=sum(b-a for spans in self.coverage.values() for a,b in spans))
        except Exception as error:
            self.active.clear()
            self.process_stop.set()
            self.update(inference='failed', message='Monitor stopped: ' + type(error).__name__)

    async def _capture(self):
        import websockets
        from dashboard.monitor_transport import USBStream, AudioPacket
        delay = 1
        last_seen = None
        disconnected_logged = False
        hop_samples = self.hop_seconds * 16000
        try:
            while self.active.is_set():
                sample_end=0
                last_window_end=0
                self.update(device='waiting', message='Waiting for the device; retry delay is bounded to 15 seconds.')
                try:
                    connection = (USBStream(self.config) if self.config.get('transport') == 'usb_serial' else
                        websockets.connect(self.config['endpoint'], open_timeout=3, close_timeout=1,
                                           max_size=65536, max_queue=4, ping_interval=5, ping_timeout=3))
                    async with connection as socket:
                        delay = 1
                        disconnected_logged = False
                        buffer = bytearray()
                        marks = deque()
                        sample_end = 0
                        next_end = 160000
                        last_mono = time.monotonic()
                        segment = uuid.uuid4().hex
                        self.update(segment_id=segment, device='connected_waiting_audio', receive_offset_seconds=0)
                        self.persist(self.base_record('lifecycle', 'stream_connected', 'usb_connected' if self.config.get('transport')=='usb_serial' else 'websocket_connected', gap_start=last_seen, gap_end=utcnow()))
                        first = True
                        while self.active.is_set():
                            try:
                                packet = await asyncio.wait_for(socket.recv(), .5)
                            except asyncio.TimeoutError:
                                if time.monotonic() - last_mono >= 3:
                                    raise TimeoutError('audio_stall')
                                continue
                            if not self.active.is_set():
                                break
                            details, transport_gap = {}, None
                            if isinstance(packet, AudioPacket):
                                details, transport_gap, packet = packet.details, packet.gap_reason, packet.pcm
                            if not isinstance(packet, bytes) or not packet:
                                continue
                            now_mono, now = time.monotonic(), utcnow()
                            # Matching the verified firmware's exact 20-ms frame avoids guessing formats.
                            if len(packet) != 640 or packet.startswith((b'RIFF', b'RF64', b'OggS')):
                                self.persist(self.base_record('gap', 'stream_unavailable', 'unexpected_packet_format'))
                                self.active.clear()
                                self.update(device='format_error', message='Packet format changed; capture stopped for re-verification.')
                                break
                            gap = now_mono - last_mono
                            if transport_gap or (not first and gap > .5):
                                self.persist(self.base_record('gap', 'stream_unavailable', transport_gap or 'host_receive_gap',
                                                              receive_gap_seconds=gap, gap_start=last_seen, gap_end=now,
                                                              unprocessed_seconds=max(0, sample_end - (next_end - hop_samples if next_end > 160000 else 0))/16000))
                                self.stop_recording()
                                segment = uuid.uuid4().hex
                                self.update(segment_id=segment, gap_count=self.state['gap_count']+1, receive_offset_seconds=0)
                                buffer.clear(); marks.clear(); sample_end=0; next_end=160000; last_window_end=0
                            first = False
                            last_mono, last_seen = now_mono, now
                            buffer.extend(packet)
                            sample_end += 320
                            marks.append((sample_end, now, details))
                            with self.lock:
                                if not self.active.is_set():
                                    break
                                self.state.update(device='capturing', last_capture=now, receive_offset_seconds=sample_end/16000,
                                            acquired_seconds=self.state['acquired_seconds']+.02,
                                            message=('Capturing via USB with sequence and CRC checks. Raw audio remains local.' if details else 'Capturing consented audio. Raw audio remains local; continuity is unverified.'))
                            self._record_packet(packet)
                            if sample_end >= next_end:
                                start = sample_end - 160000
                                while len(marks)>1 and marks[0][0] <= start:
                                    marks.popleft()
                                record = self.base_record('window', 'uncertain', 'queued',
                                    host_receive_start=marks[0][1], host_receive_end=now,
                                    segment_offset_start=start/16000, segment_offset_end=sample_end/16000,
                                    sample_rate=16000, sample_width=2, channels=1,
                                    window_seconds=10, hop_seconds=self.hop_seconds, window_index=(next_end-160000)//hop_samples)
                                record['_split_receive_times'] = [dict(host_receive_start=marks[i*50][1], host_receive_end=marks[i*50+49][1]) for i in range(10)]
                                if details:
                                    record.update(details)
                                    record.update(device_sample_start=marks[0][2]['device_sample_start'],
                                                  device_sequence_start=marks[0][2]['device_sequence_start'],
                                                  transport_continuity_verified=True)
                                with self.lock:
                                    self.pending[record['event_id']] = 10 if next_end==160000 else self.hop_seconds
                                try:
                                    self.incoming.put_nowait((record, bytes(buffer[-320000:])))
                                except queue.Full:
                                    with self.lock:
                                        self.pending.pop(record['event_id'], None)
                                    self.update(dropped_windows=self.state['dropped_windows']+1)
                                    self.persist(dict(record, record_kind='gap', status='stream_unavailable', reason='inference_backlog_window_dropped',
                                                      unprocessed_seconds=10 if next_end==160000 else self.hop_seconds))
                                last_window_end=sample_end
                                next_end += hop_samples
                            if len(buffer)>320000:
                                del buffer[:-320000]
                except ValueError:
                    self.persist(self.base_record('gap', 'stream_unavailable', 'usb_firmware_format_mismatch'))
                    self.active.clear()
                    self.update(device='format_error', message='USB firmware or format mismatch; capture stopped for verification.')
                except Exception as error:
                    if self.active.is_set():
                        if not disconnected_logged:
                            self.persist(self.base_record('gap', 'stream_unavailable', 'device_disconnected_or_unreachable',
                                                          gap_start=last_seen, gap_end=utcnow()))
                            disconnected_logged = True
                        self.update(device='disconnected', gap_count=self.state['gap_count']+1,
                                    message='Device unavailable (' + type(error).__name__ + '); automatically retrying.')
                    self.stop_recording()
                if sample_end > last_window_end:
                    self.persist(self.base_record('gap', 'stream_unavailable', 'segment_ended_before_full_window',
                        unprocessed_seconds=(sample_end-last_window_end)/16000,
                        segment_offset_start=last_window_end/16000, segment_offset_end=sample_end/16000))
                until = time.monotonic()+delay
                while self.active.is_set() and time.monotonic()<until:
                    await asyncio.sleep(.1)
                delay = min(15, delay*2)
        finally:
            self.stop_recording()
            if not self.active.is_set() and hasattr(self, 'process_stop'):
                self.process_stop.set()

    def _publish_loop(self):
        delay = 1
        last_check = 0
        while not self.shutdown.is_set():
            event = self.store.next_pending()
            if event is None:
                if time.monotonic()-last_check >= 15:
                    try:
                        self.firebase.recent(limit=1)
                        self.update(firebase='connected', last_cloud_check=utcnow())
                    except Exception:
                        self.update(firebase='unavailable', firebase_error='Firebase read failed; check authorization and network')
                    last_check=time.monotonic()
                self.shutdown.wait(.3)
                continue
            try:
                key, returned = self.firebase.publish_verified(event)
                when = self.store.verified(event, key, returned)
                self.tally.verified(event['event_id'])
                lag = None
                if event.get('host_receive_end'):
                    lag = max(0, datetime.fromisoformat(when).timestamp()-datetime.fromisoformat(event['host_receive_end']).timestamp())
                self.update(firebase='connected_verified', last_verified=when, last_delay_seconds=lag)
                delay = 1
            except Exception as error:
                message = str(error) if isinstance(error, FirebaseError) else 'Publication failed: '+type(error).__name__
                self.store.failed(event['event_id'], message)
                self.update(firebase='failed_retrying', firebase_error=message)
                self.shutdown.wait(delay)
                delay = min(30, delay*2)

    def start_recording(self):
        with self.lock:
            if not self.active.is_set() or self.state['device'] != 'capturing':
                raise ValueError('Connect and capture audio before recording a trial')
            if self.recording:
                raise ValueError('A local recording is already active')
            directory = self.path/'recordings'
            directory.mkdir(exist_ok=True)
            if sum(p.stat().st_size for p in directory.iterdir() if p.is_file()) > 20*1024*1024-960044:
                raise ValueError('Local recording storage is full; archive recordings before recording more')
            name = uuid.uuid4().hex+'.wav'
            self.recording = wave.open(str(directory/name), 'wb')
            self.recording.setparams((1,2,16000,0,'NONE','not compressed'))
            self.recording_frames=0
            self.record_files.append(name)
            self.record_files=self.record_files[-50:]
            self.state.update(recording=True, recording_file=name)
            (directory/(name+'.json')).write_text(json.dumps(dict(session_id=self.state['session_id'], segment_id=self.state['segment_id'],
                host_receive_start=utcnow(), timing_basis='host_receive', continuity_verified=False, format='s16le_mono', sample_rate=16000)))

    def _record_packet(self, packet):
        with self.lock:
            if self.recording:
                self.recording.writeframesraw(packet)
                self.recording_frames += len(packet)//2
                if self.recording_frames >= 30*16000:
                    self.stop_recording()

    def stop_recording(self):
        with self.lock:
            if self.recording:
                self.recording.close()
                self.recording=None
                self.state.update(recording=False)

    def tally_snapshot(self):
        with self.lock:
            state = dict(self.state, running=self.active.is_set())
        self.tally.advance(state)
        return self.tally.snapshot()

    def action(self, payload):
        action=payload.get('action')
        if action=='start':
            return self.start()
        if action=='stop':
            return self.stop()
        if action=='record':
            self.start_recording()
        elif action=='record_stop':
            self.stop_recording()
        elif action=='tally_start':
            if self.config.get('simple_monitor'):
                raise ValueError('Scored trials are disabled in the simple monitor')
            with self.lock:
                if not self.active.is_set() or self.state['device'] != 'capturing' or self.state['inference'] not in {'monitoring','waiting_for_audio'}:
                    raise ValueError('Wait for microphone capture and the model before starting a tally trial')
                self.tally.begin(self.state['session_id'], self.state['segment_id'], self.state['receive_offset_seconds'])
        elif action=='tally_review':
            if payload.get('confirmed') is not True:
                raise ValueError('Confirm that the tally covers the entire trial, including sounds with zero occurrences')
            self.tally.review(payload.get('trial_id'), payload.get('actual'), payload.get('context'))
        elif action=='tally_exclude':
            self.tally.exclude(payload.get('trial_id'))
        elif action=='trial':
            self.store.trial(self.state['session_id'], self.state['segment_id'], payload.get('expected'),
                             payload.get('review','unreviewed'), self.state['receive_offset_seconds'])
        else:
            raise ValueError('Unknown device action')
        return self.snapshot()



def main():
    from dashboard.monitor_live import main as run
    run()

if __name__ == '__main__':
    main()
