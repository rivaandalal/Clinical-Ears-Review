"""Local Clinical Ears live dashboard: completed ten-second packets and persistent history."""
import argparse
import json
import os
from pathlib import Path
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from dashboard.device import Monitor, Lease, ROOT, DATA
from dashboard.device_bundle import device_bundle
from dashboard.monitor_cloud import FirebaseClient, FirebaseConfig

ASSETS = Path(__file__).parent / 'live'


def handler_class(monitor, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def valid_host(self):
            return self.headers.get('Host') in {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}

        def reply(self, status, value, mime='application/json', download=False):
            body = json.dumps(value, allow_nan=False).encode() if mime == 'application/json' else value
            self.send_response(status)
            for key, val in {'Content-Type': mime, 'Content-Length': str(len(body)), 'Cache-Control': 'no-store',
                             'X-Content-Type-Options': 'nosniff',
                             'Content-Security-Policy': "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; font-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'"}.items():
                self.send_header(key, val)
            if download: self.send_header('Content-Disposition', 'attachment; filename="monitor-history.json"')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self.valid_host(): return self.reply(403, {'error': 'Use the localhost dashboard address'})
            request = urlsplit(self.path)
            try:
                if request.path == '/api/device':
                    # Status bursts must never hide the latest completed audio.
                    rows={r['sequence']:r for r in monitor.store.recent(20)+monitor.store.recent(30,kind='window')}
                    return self.reply(200, dict(status=monitor.snapshot(), records=sorted(rows.values(),key=lambda r:-r['sequence']), csrf_token=token))
                if request.path == '/api/history':
                    before = parse_qs(request.query).get('before', [None])[0]
                    before = int(before) if before is not None else None
                    if before is not None and not 0 < before < 2**63: raise ValueError('Invalid history cursor')
                    return self.reply(200, {'records': monitor.store.recent(50, before, kind='window')})
                if request.path == '/history.json':
                    return self.reply(200, dict(model=monitor.selection, records=monitor.store.recent(600),
                                               timing=monitor.snapshot()['timing']), download=True)
                assets = {'/': ('index.html', 'text/html; charset=utf-8'),
                          '/style.css': ('style.css', 'text/css; charset=utf-8'),
                          '/app.js': ('app.js', 'text/javascript; charset=utf-8')}
                if request.path in assets:
                    name, mime = assets[request.path]
                    return self.reply(200, (ASSETS/name).read_bytes(), mime)
                if request.path == '/fonts/SourceSans3VF-Upright.woff2':
                    return self.reply(200, (ASSETS.parent/'fonts/SourceSans3VF-Upright.woff2').read_bytes(), 'font/woff2')
                return self.reply(404, {'error': 'Page not found'})
            except (ValueError, OSError):
                return self.reply(400, {'error': 'Unable to read that dashboard resource'})

        def do_POST(self):
            port = self.server.server_port
            if (not self.valid_host() or self.headers.get('Origin') not in {f'http://127.0.0.1:{port}', f'http://localhost:{port}'}
                or self.headers.get('X-CE-Token') != token):
                return self.reply(403, {'error': 'Refresh the local dashboard before using its controls'})
            if self.path != '/api/device': return self.reply(404, {'error': 'Page not found'})
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 1024: raise ValueError('Invalid request size')
                request = json.loads(self.rfile.read(size))
                if request.get('action') == 'start': result = monitor.start()
                elif request.get('action') == 'stop': result = monitor.stop()
                else: raise ValueError('Choose Start or Stop')
                return self.reply(200, {'status': result})
            except (ValueError, RuntimeError, TypeError, AttributeError) as error:
                return self.reply(400, {'error': str(error)[:400]})
    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--config', type=Path, default=DATA/'config.json')
    parser.add_argument('--start', action='store_true')
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    device_bundle(ROOT, config)
    if config.get('legacy_resource_directory'):
        os.environ['CE_MONITOR_LEGACY_RESOURCE_DIR'] = config['legacy_resource_directory']
    lease = Lease(DATA/'service.lock')
    firebase = FirebaseClient(FirebaseConfig(mode='production', database_url=config['database_url'],
                              path='clinical_ears_v2/device_validation', writes=True))
    monitor = Monitor(config, firebase)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_class(monitor, secrets.token_urlsafe(32)))
    server.daemon_threads = True
    print(f'Clinical Ears live dashboard: http://127.0.0.1:{args.port}/', flush=True)
    if args.start:
        try: monitor.start()
        except (ValueError, RuntimeError) as error:
            monitor.update(device='setup_required', message=str(error))
            print('Acquisition not started: ' + str(error), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        monitor.stop()
        monitor.shutdown.set()
        monitor.publisher.join(timeout=12)
        server.server_close()
        lease.close()


if __name__ == '__main__':
    main()
