#!/usr/bin/env python
"""PathGennie protocol explorer: loopback-only HTTP app, one isolated computation at a time.

    server.py [--port N] [--open]          interactive app
    server.py --batch CONFIG.json [--out DIR]  headless run of an exported configuration
"""
from pathlib import Path
import argparse, errno, gzip, hashlib, io, json, mimetypes, os, re, signal, subprocess, sys, threading, uuid, \
    webbrowser, zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
STATIC = HERE / 'static'
JOBS = HERE / 'runs'
DEMO = HERE / 'demo.json'
LOCK = threading.Lock()
PROCESSES = {}
COMPRESSIBLE = ('application/json', 'text/', 'application/javascript', 'image/svg+xml')
_CACHE = {}   # path -> (stamp, etag, raw, gzipped)


def _model():
    # Imported lazily: OpenMM/PyTorch load only where they are needed.
    import model
    return model


def atomic_json(file, value):
    tmp = Path(file).with_suffix('.tmp')
    tmp.write_text(json.dumps(value, allow_nan=False, separators=(',', ':')))
    tmp.replace(file)


def worker(directory):
    directory = Path(directory)
    try:
        _model().run_protocol(json.loads((directory / 'config.json').read_text()), directory)
    except BaseException as e:
        import traceback
        traceback.print_exc()
        file = directory / 'status.json'
        state = json.loads(file.read_text()) if file.exists() else {}
        state.update(status='failed', error=str(e))
        atomic_json(file, state)
        (directory / 'live.json').unlink(missing_ok=True)   # the walkers it showed are saved in their ensemble folder
        raise


def batch(config_file, out):
    """Run one configuration without a browser; the result is replayable in the app."""
    m = _model()
    config = m.validate(json.loads(Path(config_file).read_text()))
    if out is None:
        JOBS.mkdir(exist_ok=True)
        out = JOBS / uuid.uuid4().hex[:12]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out / 'config.json', config)
    print(f'Running {config["potential"]} ({config["preset"]}) into {out}', flush=True)
    data = m.run_protocol(config, out)
    last = data['stages'][-1]
    check = f'{last["arrivals"]}/{len(last["walkers"])} walkers arrived on the final path' if last.get('check') else ''
    print(f'Done: {config["iterations"]} iterations, {check}, final barrier {last["path"]["barrier"]:.2f} kJ/mol, '
          f'ZTS {data["zts"]["barrier"]:.2f} kJ/mol ({"converged" if data["zts"]["converged"] else "not converged"}).')
    return 0


def job_path(identifier):
    if not re.fullmatch('[a-f0-9]{12}', identifier):
        raise ValueError('Invalid run identifier')
    p = JOBS / identifier
    if not p.is_dir():
        raise FileNotFoundError('Run not found')
    return p


def cached_file(file):
    """Raw and gzipped bytes of a file, rebuilt only when it changes on disk."""
    st = file.stat()
    stamp = (st.st_mtime_ns, st.st_size)
    hit = _CACHE.get(file)
    if hit and hit[0] == stamp:
        return hit[1:]
    raw = file.read_bytes()
    etag = '"' + hashlib.blake2b(raw, digest_size=12).hexdigest() + '"'
    entry = (stamp, etag, raw, gzip.compress(raw, 6) if len(raw) > 1024 else None)
    _CACHE[file] = entry
    return entry[1:]


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        pass

    def send(self, value, status=200, mime='application/json', etag=None, cache='no-store', gz=None):
        body = json.dumps(value, allow_nan=False).encode() if mime == 'application/json' else value
        if etag and self.headers.get('If-None-Match') == etag:
            self.send_response(304)
            self.send_header('ETag', etag)
            self.send_header('Cache-Control', cache)
            self.send_header('Content-Length', '0')
            return self.end_headers()
        encoding = None
        if 'gzip' in self.headers.get('Accept-Encoding', '') and mime.startswith(COMPRESSIBLE) and len(body) > 1024:
            body, encoding = (gz if gz is not None else gzip.compress(body, 6)), 'gzip'
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', cache)
        self.send_header('X-Content-Type-Options', 'nosniff')
        if encoding:
            self.send_header('Content-Encoding', encoding)
            self.send_header('Vary', 'Accept-Encoding')
        if etag:
            self.send_header('ETag', etag)
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, file, mime, cache='no-cache'):
        etag, raw, gz = cached_file(file)
        self.send(raw, mime=mime, etag=etag, cache=cache, gz=gz)

    def do_GET(self):
        try:
            self.get()
        except FileNotFoundError as e:
            self.send({'error': str(e)}, 404)
        except (ValueError, KeyError) as e:
            self.send({'error': str(e)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def get(self):
        path = urlparse(self.path).path
        if path == '/api/catalog':
            m = _model()
            return self.send(dict(potentials=m.POTENTIALS, presets=m.PRESETS, demo=DEMO.exists(),
                                  backends=m.BACKENDS, available=m.available_backends(),
                                  defaults={p: {k: m.defaults(p, k) for k in m.PRESETS} for p in m.POTENTIALS}))
        if path == '/api/demo':
            return self.send_file(DEMO, 'application/json; charset=utf-8')
        if path == '/api/runs':
            m, items = _model(), []
            for folder in sorted(JOBS.glob('*'), key=lambda p: p.stat().st_mtime, reverse=True):
                if (folder / 'status.json').exists():
                    state = json.loads((folder / 'status.json').read_text())
                    config = json.loads((folder / 'config.json').read_text()) if (folder / 'config.json').exists() else {}
                    if config.get('potential') not in m.POTENTIALS:   # e.g. runs of a potential since removed
                        continue
                    items.append(dict(id=folder.name, potential=config.get('potential'), preset=config.get('preset'),
                                      **state))
            return self.send(items)
        match = re.fullmatch(r'/api/jobs/([a-f0-9]{12})(?:/(data|export|live))?', path)
        if match:
            identifier, part = match.groups()
            folder = job_path(identifier)
            if part == 'live':   # the ensemble being sampled; absent between ensembles' end and the run's end
                file = folder / 'live.json'
                try:
                    return self.send_file(file, 'application/json; charset=utf-8')
                except FileNotFoundError:
                    return self.send(None)
            if part == 'data':
                file = folder / 'data.json'
                return self.send_file(file, 'application/json; charset=utf-8') if file.exists() else self.send(None)
            if part == 'export':
                buffer = io.BytesIO()
                with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
                    for file in sorted(folder.rglob('*')):
                        if file.is_file() and file.suffix in ('.json', '.npz', '.npy', '.log'):
                            archive.write(file, f'{identifier}/{file.relative_to(folder)}')
                self.send(buffer.getvalue(), mime='application/zip')
                return
            state = json.loads((folder / 'status.json').read_text())
            process = PROCESSES.get(identifier)
            if process and process.poll() is not None and state['status'] == 'running':
                state.update(status='failed', error='Worker exited unexpectedly. See worker.log.')
                atomic_json(folder / 'status.json', state)
            state['config'] = json.loads((folder / 'config.json').read_text())
            return self.send(state)
        file = (STATIC / ('index.html' if path == '/' else path.lstrip('/'))).resolve()
        if not file.is_relative_to(STATIC.resolve()) or not file.is_file():
            raise FileNotFoundError('Not found')
        mime = mimetypes.guess_type(file)[0] or 'application/octet-stream'
        if mime == 'text/javascript':
            mime = 'application/javascript'
        # The 4.6 MB vendor bundle never changes: let the browser keep it.
        cache = 'public, max-age=604800, immutable' if 'vendor' in file.parts else 'no-cache'
        return self.send_file(file, mime + ('; charset=utf-8' if mime.startswith('text/') else ''), cache)

    def do_POST(self):
        try:
            self.post()
        except (ValueError, KeyError, TypeError) as e:
            self.send({'error': str(e)}, 400)
        except FileNotFoundError as e:
            self.send({'error': str(e)}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def post(self):
        # A third-party web page must not start local computations.
        port = self.server.server_port
        if self.headers.get('Host', '') not in (f'127.0.0.1:{port}', f'localhost:{port}'):
            return self.send({'error': 'Localhost access required'}, 403)
        origin = self.headers.get('Origin')
        if origin and origin not in (f'http://127.0.0.1:{port}', f'http://localhost:{port}'):
            return self.send({'error': 'Cross-origin requests are not allowed'}, 403)
        length = int(self.headers.get('Content-Length', '0'))
        if length > 32768:
            raise ValueError('Configuration too large')
        value = json.loads(self.rfile.read(length)) if length else {}
        m = _model()
        if self.path == '/api/surface':
            return self.send(m.surface(m.validate(value)))
        if self.path == '/api/jobs':
            config = m.validate(value)
            with LOCK:
                if any(p.poll() is None for p in PROCESSES.values()):
                    return self.send({'error': 'A run is already active. Stop it before starting another.'}, 409)
                identifier = uuid.uuid4().hex[:12]
                folder = JOBS / identifier
                folder.mkdir(parents=True)
                atomic_json(folder / 'config.json', config)
                atomic_json(folder / 'status.json', dict(status='running', phase='starting', iteration=0, walker=0,
                                                         elapsed=0))
                with (folder / 'worker.log').open('wb') as log:
                    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
                    process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker', str(folder)],
                                               stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                PROCESSES[identifier] = process
            return self.send({'id': identifier}, 202)
        match = re.fullmatch('/api/jobs/([a-f0-9]{12})/cancel', self.path)
        if match:
            identifier = match[1]
            folder = job_path(identifier)
            with LOCK:
                process = PROCESSES.get(identifier)
                if process and process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=10)
                    state = json.loads((folder / 'status.json').read_text())
                    state.update(status='cancelled', phase='cancelled')
                    atomic_json(folder / 'status.json', state)
                    (folder / 'live.json').unlink(missing_ok=True)
            return self.send({'status': 'cancelled'})
        raise FileNotFoundError('Endpoint not found')


def bind(port, tries=10):
    """Bind to ``port``; if it is taken, use the next free one."""
    for candidate in range(port, port + tries):
        try:
            return ThreadingHTTPServer(('127.0.0.1', candidate), Handler)
        except OSError as e:
            if e.errno != errno.EADDRINUSE or port == 0:
                raise
    raise OSError(f'Ports {port}-{port + tries - 1} are all in use; pass --port')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', type=int, default=8765, help='first port to try (default 8765)')
    parser.add_argument('--open', action='store_true', help='open the app in the default browser')
    parser.add_argument('--batch', metavar='CONFIG', help='run an exported configuration without the browser')
    parser.add_argument('--out', help='output directory for --batch (default runs/<id>)')
    parser.add_argument('--worker', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if args.batch:
        return batch(args.batch, args.out)
    JOBS.mkdir(exist_ok=True)
    # Interrupted jobs remain reviewable after a server restart.
    for file in JOBS.glob('*/status.json'):
        state = json.loads(file.read_text())
        if state['status'] == 'running':
            state.update(status='interrupted', phase='interrupted')
            atomic_json(file, state)
    server = bind(args.port)
    url = f'http://127.0.0.1:{server.server_port}'
    print(f'PathGennie protocol explorer  →  {url}   (Ctrl+C to stop)', flush=True)
    if args.open:
        threading.Timer(.4, webbrowser.open, (url,)).start()
    # Warm the scientific stack and the replay cache so the first page load is quick.
    threading.Thread(target=lambda: (_model(), DEMO.exists() and cached_file(DEMO)), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for process in PROCESSES.values():
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        server.server_close()


if __name__ == '__main__':
    sys.exit(main())
