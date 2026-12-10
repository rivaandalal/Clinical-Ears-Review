#!/usr/bin/env python3
"""Bounded file and ESP32 inference; the public CLI applies the selected model policy."""
import argparse
import asyncio
import contextlib
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

# Must precede NumPy/TensorFlow imports; can be overridden by --threads later.
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(variable, '1')

import numpy as np
from clinical_ears.core import DecisionConfig, PCMWindowBuffer, decide_scores, inspect_audio, result
from clinical_ears.backends import ROOT, YamnetBackend, configure_threads


def emit(record, output=None):
    record = dict(timestamp=datetime.now(timezone.utc).isoformat(), **record)
    line = json.dumps(record, allow_nan=False)
    print(line, flush=True)
    if output:
        with Path(output).open('a') as stream:
            stream.write(line + '\n')


def classify(audio, sample_rate, backend, config, live=False):
    early = inspect_audio(audio, sample_rate, live=live, config=config)
    if early is not None:
        return early
    minimum = (getattr(backend, 'metadata', None) or {}).get('minimum_audio_seconds', .975)
    if not np.isfinite(minimum) or not .25 <= minimum <= .975:
        raise ValueError('Unsupported model minimum_audio_seconds')
    if len(audio) < int(sample_rate * minimum):
        return result('uncertain', 'audio_too_short_for_model')
    started = time.monotonic()
    scores, classes = backend.predict(audio, sample_rate)
    decision = decide_scores(scores, classes, config)
    if hasattr(backend, 'last_context_scores'):
        decision['pretrained_context_scores'] = backend.last_context_scores
    decision['inference_seconds'] = round(time.monotonic() - started, 4)
    if getattr(backend, 'apply_ambient_scope', False):
        from clinical_ears.ambient_scope import apply_scope
        decision = apply_scope(decision)
    return decision


def settings(args):
    thresholds = {}
    if args.thresholds:
        thresholds = json.loads(Path(args.thresholds).read_text())
        if not isinstance(thresholds, dict):
            raise ValueError('--thresholds must contain a JSON object of exact class names to cutoffs')
    config = DecisionConfig(args.silence_dbfs, args.threshold, args.margin, thresholds)
    configure_threads(args.threads)
    backend = YamnetBackend(args.model_dir, args.threads, args.yamnet_handle)
    backend.apply_ambient_scope = getattr(args, 'apply_ambient_scope', False)
    if backend.metadata and args.window != 10:
        raise ValueError('The saved model requires a 10-second maximum window')
    if not 0 < args.hop <= args.window <= 30:
        raise ValueError('Require 0 < --hop <= --window <= 30 seconds')
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    return backend, config


def predict_file(args):
    import soundfile as sf
    backend, config = settings(args)
    # Read bounded windows from disk; never load a long overnight recording at once.
    with sf.SoundFile(args.audio) as stream:
        sr, length = stream.samplerate, len(stream)
        window, hop = round(args.window * sr), round(args.hop * sr)
        if not length:
            emit(result('stream_unavailable', 'empty_audio_file'), args.output)
            return
        for start in range(0, length, hop):
            if getattr(args, 'guard_resources', False):
                from clinical_ears.resources import guard
                guard(getattr(args, 'activity_monitor', False))
            stream.seek(start)
            audio = stream.read(window, dtype='float32', always_2d=True)
            # Files can be stereo; ESP32 live input must be mono PCM16.
            audio = audio.mean(axis=1)
            decision = classify(audio, sr, backend, config)
            emit(dict(source=str(Path(args.audio).resolve()), model_id=backend.model_dir.name if hasattr(backend, 'model_dir') else 'unspecified', start_seconds=start/sr,
                      end_seconds=(start+len(audio))/sr, **decision), args.output)
            if start + window >= length:
                break


async def monitor(args, combined_backend=None):
    import websockets
    if combined_backend is None:
        backend, config = settings(args)
    else:
        backend = combined_backend
        config = next(iter(backend.configs.values()))
    if args.sample_rate <= 0 or args.seconds < 0 or args.stall_seconds <= 0:
        raise ValueError('Sample rate/stall timeout must be positive, duration nonnegative')
    # Load before connection so first download cannot masquerade as stream latency.
    await asyncio.to_thread(backend.load)
    queue = asyncio.Queue(maxsize=2)
    buffer = PCMWindowBuffer(args.sample_rate, args.window, args.hop, max_seconds=30)
    state = {'generation': 0}
    resource_stop = asyncio.Event()
    started = time.monotonic()
    last_packet = started
    last_end = None

    def discontinuity(reason):
        state['generation'] += 1
        buffer.reset()
        while not queue.empty():
            queue.get_nowait()
            queue.task_done()
        emit(result('stream_unavailable', reason, stream_epoch=state['generation']), args.output)

    async def consume():
        while True:
            epoch, start, audio, received = await queue.get()
            try:
                if getattr(args, 'guard_resources', False):
                    from clinical_ears.resources import guard
                    try:
                        guard(getattr(args, 'activity_monitor', False))
                    except RuntimeError as exc:
                        # A pressure stop ends this workload, including the
                        # producer and socket; it is not a recoverable bad window.
                        state['resource_error'] = str(exc)
                        discontinuity('resource_stop: ' + str(exc))
                        resource_stop.set()
                        return
                if combined_backend is None:
                    decision = await asyncio.to_thread(classify, audio, args.sample_rate, backend, config, True)
                else:
                    early = inspect_audio(audio, args.sample_rate, live=True, config=config)
                    decision = backend._early(early) if early else await asyncio.to_thread(backend.classify, audio, args.sample_rate)
                if epoch == state['generation']:
                    emit(dict(stream_epoch=epoch, model_id=backend.model_dir.name if hasattr(backend, 'model_dir') else 'unspecified', start_seconds=start/args.sample_rate,
                              end_seconds=(start+len(audio))/args.sample_rate,
                              processing_delay_seconds=round(time.monotonic()-received, 3), **decision), args.output)
            except Exception as exc:
                discontinuity('inference_failed: ' + str(exc))
            finally:
                queue.task_done()

    async def receive_or_stop(socket, timeout):
        """Wake a waiting producer immediately if the consumer must stop."""
        received = asyncio.create_task(socket.recv())
        stopped = asyncio.create_task(resource_stop.wait())
        try:
            done, _ = await asyncio.wait((received, stopped), timeout=timeout,
                                         return_when=asyncio.FIRST_COMPLETED)
            if stopped in done:
                return None
            if not done:
                raise asyncio.TimeoutError
            return received.result()
        finally:
            for task in (received, stopped):
                if not task.done():
                    task.cancel()
            await asyncio.gather(received, stopped, return_exceptions=True)

    consumer = asyncio.create_task(consume())
    try:
        async with websockets.connect(args.url, max_size=262144, max_queue=4, open_timeout=10) as socket:
            started = last_packet = time.monotonic()
            emit(dict(status='stream_connected', reason='awaiting_audio', sample_rate=args.sample_rate,
                      format='signed little-endian PCM16 mono', probability_calibrated=False), args.output)
            while not args.seconds or time.monotonic() - started < args.seconds:
                remaining = args.seconds - (time.monotonic()-started) if args.seconds else args.stall_seconds
                timeout = min(args.stall_seconds, max(.001, remaining))
                try:
                    message = await receive_or_stop(socket, timeout)
                except asyncio.TimeoutError:
                    if args.seconds and time.monotonic()-started >= args.seconds:
                        break
                    discontinuity('no_audio_packets')
                    break
                if resource_stop.is_set():
                    break
                now = time.monotonic()
                if not isinstance(message, bytes) or not message:
                    if now - last_packet >= args.stall_seconds:
                        discontinuity('no_binary_audio_packets')
                        break
                    continue
                if now - last_packet > args.stall_seconds:
                    discontinuity('audio_gap')
                last_packet = now
                try:
                    windows = buffer.push(message)
                except BufferError:
                    discontinuity('audio_buffer_overflow')
                    continue
                for start, audio in windows:
                    if queue.full():
                        discontinuity('inference_backlog_audio_gap')
                        break
                    queue.put_nowait((state['generation'], start, audio, now))
                    last_end = now
            if last_end is None:
                emit(result('stream_unavailable', 'insufficient_audio_for_one_window'), args.output)
            await queue.join()
    except (OSError, websockets.exceptions.WebSocketException) as exc:
        discontinuity('connection_failed: ' + str(exc))
    finally:
        consumer.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await consumer
        emit(dict(status='monitoring_stopped', reason='resource_stop' if resource_stop.is_set() else 'session_ended'), args.output)
    if resource_stop.is_set():
        raise RuntimeError(state['resource_error'])


def doctor():
    packages = {}
    for name in ['numpy', 'scipy', 'soundfile', 'tensorflow', 'tensorflow-hub', 'tf-keras', 'scikit-learn', 'websockets']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    from clinical_ears.selection import selected_model
    from clinical_ears.artifacts import sha256_directory
    from clinical_ears.policy import prediction_arguments
    model = None
    model_error = None
    try:
        model = selected_model()
        if (model / 'ensemble.json').is_file():
            from clinical_ears.combined import read_bundle
            bundle = read_bundle(model)
            expert = next(iter(bundle['experts'].values()))
            metadata = json.loads((ROOT / expert['directory'] / 'metadata.json').read_text())
        else:
            prediction_arguments(Path('unused.wav'), model, ROOT / '.cache/yamnet')
            metadata = json.loads((model / 'metadata.json').read_text())
            from clinical_ears.backends import verify_artifacts
            verify_artifacts(model, metadata)
        backbone_ready = sha256_directory(ROOT / '.cache/yamnet') == metadata['backbone_sha256']
    except (OSError, ValueError, KeyError) as error:
        model_error = str(error)
        backbone_ready = False
    report = dict(python=sys.version.split()[0], architecture=platform.machine(),
                  packages=packages, repository=str(ROOT),
                  selected_model=str(model.relative_to(ROOT)) if model else None,
                  model_error=model_error, backbone_ready=backbone_ready,
                  note='Scores are not calibrated probabilities. The dashboard uses this same selected model.')
    print(json.dumps(report, indent=2))
    return 0 if all(packages.values()) and not model_error and backbone_ready else 1


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('doctor', help='Check installation without loading audio models')
    for name in ['predict', 'stream']:
        c = sub.add_parser(name)
        if name == 'predict':
            c.add_argument('audio', help='Audio file supported by libsndfile, e.g. WAV/FLAC')
        else:
            c.add_argument('--url', required=True, help='ESP32 WebSocket URL, e.g. ws://192.168.0.129:81')
            c.add_argument('--sample-rate', type=int, default=16000, help='Actual verified firmware rate; PCM16 mono only')
            c.add_argument('--seconds', type=float, default=60, help='Bounded session length; 0 explicitly runs continuously')
            c.add_argument('--stall-seconds', type=float, default=5)
        c.add_argument('--backend', choices=['yamnet'], default='yamnet')
        c.add_argument('--model-dir', type=Path)
        c.add_argument('--yamnet-handle', help='Local cached YAMNet SavedModel or trusted TF Hub handle')
        c.add_argument('--threads', type=int, default=1)
        c.add_argument('--window', type=float, default=10, help='10 preserves saved model training window; shorter is experimental')
        c.add_argument('--hop', type=float, default=2)
        c.add_argument('--threshold', type=float, default=.65, help='Provisional raw score cutoff, not calibrated confidence')
        c.add_argument('--margin', type=float, default=.15)
        c.add_argument('--silence-dbfs', type=float, default=-55)
        c.add_argument('--thresholds', type=Path, help='Held-out tuned per-class cutoffs as JSON')
        c.add_argument('--output', type=Path, help='Append decisions to a local JSONL file')
    return p


def main():
    args = parser().parse_args()
    try:
        if args.command == 'doctor':
            return doctor()
        if args.command == 'predict':
            predict_file(args)
        else:
            asyncio.run(monitor(args))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(json.dumps(result('stream_unavailable', str(exc))), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
