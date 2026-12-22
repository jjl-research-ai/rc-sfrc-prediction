"""Local browser GUI. All calculation and file processing stays on this machine."""
import argparse
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import secrets
import threading
from urllib.parse import urlparse
import webbrowser

import pandas as pd
from rc_sfrc.io import read_input_csv, prediction_csv, MAX_BYTES, MAX_ROWS
from rc_sfrc.prediction import ROOT, predict, predict_source
from rc_sfrc.assets import MissingAssetsError, runtime_ready, available_models

PREDICTION_LOCK = threading.Lock()


def run_prediction(payload, *, root=None):
    if not isinstance(payload, dict):
        raise ValueError('Expected a JSON object.')
    if 'csv' in payload and 'rows' in payload:
        raise ValueError('Choose one input format: csv or rows.')
    if 'csv' in payload:
        if not isinstance(payload['csv'], str):
            raise ValueError('csv must be text.')
        frame = read_input_csv(payload['csv'])
    else:
        rows = payload.get('rows')
        if not isinstance(rows, list) or not rows or len(rows) > MAX_ROWS or any(not isinstance(r, dict) for r in rows):
            raise ValueError(f'Provide 1–{MAX_ROWS} input rows.')
        if any(isinstance(v, (list, dict)) for r in rows for v in r.values()):
            raise ValueError('Input cells must contain scalar values.')
        frame = pd.DataFrame(rows)
    options = payload.get('options', {})
    if not isinstance(options, dict):
        raise ValueError('options must be a JSON object.')
    allowed = {'mode', 'family', 'variant', 'group', 'target', 'source_mode'}
    if set(options) - allowed:
        raise ValueError('Unknown prediction option.')
    mode = options.get('mode', 'sfrc')
    if mode not in ('sfrc', 'source'):
        raise ValueError('mode must be sfrc or source.')
    # Choose the model directory at server startup only. Never accept a path from the request.
    runtime = {} if root is None else {'root': root}
    # threadpoolctl changes process-level settings, so serialize model inference.
    with PREDICTION_LOCK:
        if mode == 'source':
            if options.get('source_mode', 'auto') != 'auto':
                raise ValueError('RC source-only prediction uses automatic mode.')
            result = predict_source(frame, options.get('target', 'Vu_kN'), **runtime)
        else:
            result = predict(frame, **runtime, **{k: v for k, v in options.items() if k != 'mode'})
    messages = []
    for column, message in [('manual_source_override', 'Manual source values change the conditions used to validate the automatic model.'),
                            ('nonpositive_prediction', 'At least one prediction is zero or negative. The output retains the original values.'),
                            ('source_nonpositive', 'At least one RC source prediction is zero or negative.')]:
        if column in result and result[column].any():
            messages.append(message)
    outside = result.outside_marginal_training_range.ne('').sum()
    if outside:
        messages.append(f'Rows with inputs outside the training range: {outside}. See outside_marginal_training_range in the results CSV.')
    return {'rows': json.loads(result.head(100).to_json(orient='records', double_precision=15)),
            'count': len(result), 'preview_count': min(100, len(result)),
            'csv': prediction_csv(result), 'warnings': messages}


def make_server(port=8765, *, root=None):
    if root is not None:
        root = Path(root).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f'Run directory not found: {root}')
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def send_body(self, status, data, content_type):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, status, obj):
            self.send_body(status, json.dumps(obj, ensure_ascii=False, allow_nan=False).encode(), 'application/json; charset=utf-8')

        def valid_host(self):
            return self.headers.get('Host') in (f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}')

        def do_GET(self):
            if not self.valid_host():
                return self.send_json(403, {'error': 'Local host required.'})
            path = urlparse(self.path).path
            files = {'/': ('study.html', 'text/html; charset=utf-8'),
                     '/workspace': ('index.html', 'text/html; charset=utf-8'),
                     '/study': ('study.html', 'text/html; charset=utf-8'),
                     '/study.js': ('study.js', 'text/javascript; charset=utf-8'),
                     '/study.css': ('study.css', 'text/css; charset=utf-8'),
                     '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
                     '/style.css': ('style.css', 'text/css; charset=utf-8')}
            if path == '/api/session':
                runtime = {} if root is None else {'root': root}
                inventory = available_models(**runtime)
                # Only the unconfigured study view can display the saved example.
                # Model inference never reads it, even when model files are missing.
                if root is None and not inventory['deployments'] and not inventory['source_families']:
                    try:
                        example = (ROOT / 'examples' / 'D1_example.json').read_text(encoding='utf-8')
                        inventory['example'] = json.loads(example)
                    except (OSError, ValueError):
                        pass  # A missing example must not block model discovery.
                return self.send_json(200, {
                    'token': token, 'assets_ready': runtime_ready(**runtime),
                    'run_name': root.name if root is not None else ROOT.name,
                    **inventory,
                })
            if path == '/health':
                return self.send_json(200, {'status': 'ok'})
            if path in files:
                filename, mime = files[path]
                return self.send_body(200, (ROOT / 'web' / filename).read_bytes(), mime)
            self.send_json(404, {'error': 'Not found.'})

        def do_POST(self):
            if not self.valid_host() or not secrets.compare_digest(self.headers.get('X-Session-Token', ''), token):
                return self.send_json(403, {'error': 'Reload the local GUI to obtain a valid session.'})
            origin = self.headers.get('Origin')
            if origin and origin not in (f'http://127.0.0.1:{self.server.server_port}', f'http://localhost:{self.server.server_port}'):
                return self.send_json(403, {'error': 'Cross-origin request denied.'})
            if self.path != '/api/predict':
                return self.send_json(404, {'error': 'Not found.'})
            if self.headers.get_content_type() != 'application/json':
                return self.send_json(415, {'error': 'Expected application/json.'})
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= MAX_BYTES * 2:
                    raise ValueError('Request body is empty or too large.')
                self.connection.settimeout(30)
                payload = json.loads(self.rfile.read(size))
                result = run_prediction(payload, root=root)
                self.send_json(200, result)
            except MissingAssetsError as ex:
                self.send_json(503, {'error': str(ex)})
            except (ValueError, TypeError, KeyError, OSError, RuntimeError) as ex:
                self.send_json(400, {'error': str(ex)})
            except Exception:
                import traceback
                traceback.print_exc()
                self.send_json(500, {'error': 'Prediction failed. See the terminal for details.'})

        def log_message(self, fmt, *args):
            pass

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true')
    views = parser.add_mutually_exclusive_group()
    views.add_argument('--study', action='store_true',
                       help='Open the single-beam study view in Fig. D1 (default).')
    views.add_argument('--workspace', action='store_true',
                       help='Open the full workspace for batch and RC-only predictions.')
    parser.add_argument('--run', type=Path,
                        help='Trusted model directory produced by train.py (defaults to the repository root).')
    args = parser.parse_args()
    if args.run is not None and not args.run.expanduser().is_dir():
        parser.error(f'Run directory not found: {args.run}')
    try:
        server = make_server(args.port, root=args.run)
    except OSError as ex:
        parser.exit(2, f'Cannot start local GUI: {ex}. Try --port 8766.\n')
    url = f'http://127.0.0.1:{server.server_port}'
    if args.workspace:
        url += '/workspace'
    elif args.study:
        url += '/study'
    print(f'RC / SFRC Prediction Studio: {url}\nStop with Ctrl+C.', flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
