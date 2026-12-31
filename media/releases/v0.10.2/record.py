"""Capture the loopback Pi SSE feed. Run in the same locked scope as bel-server."""
import http.client
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

PROMPT = 'Write a Rust program that generates the Fibonacci sequence.'
MODEL = 'nemochonk'
OUT = Path(__file__).resolve().parent


class Recorder(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != '/v1/chat/completions':
            return self.send_error(404)
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        assert body['stream'] and body['model'] == MODEL
        body.update(reasoning_effort="low", max_completion_tokens=1600, timings_per_token=True, temperature=0, seed=42, cache_prompt=False,
                    stream_options={'include_usage': True})
        conn = http.client.HTTPConnection('127.0.0.1', 18437, timeout=180)
        trace = {'pi': version, 'request': body, 'events': []}
        start = time.monotonic()
        conn.request('POST', self.path, json.dumps(body), {'Content-Type': 'application/json'})
        response = conn.getresponse()
        if response.status != 200:
            print(response.read(), flush=True)
            return self.send_error(response.status)
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        for line in response:
            elapsed = time.monotonic() - start
            if line.startswith(b'data: ') and not line.startswith(b'data: [DONE]'):
                trace['events'].append([elapsed, json.loads(line[6:])])
            self.wfile.write(line)
        trace['elapsed'] = time.monotonic() - start
        (OUT / f'{label}.json').write_text(json.dumps(trace))
        print(label, len(trace['events']), trace['elapsed'], trace['events'][-1], flush=True)
        conn.close()


if __name__ == '__main__':
    version = subprocess.check_output(['pi', '--version'], text=True).strip()
    with tempfile.TemporaryDirectory() as root, HTTPServer(('127.0.0.1', 0), Recorder) as proxy:
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        provider = {'baseUrl': f'http://127.0.0.1:{proxy.server_port}/v1', 'api': 'openai-completions',
                    'apiKey': 'local', 'models': [{'id': MODEL, 'name': 'NemoChonk Nano 95B-A7B',
                    'contextWindow': 4096, 'maxTokens': 1024, 'reasoning': False}]}
        Path(root, 'models.json').write_text(json.dumps({'providers': {'betelgeuse': provider}}))
        for label in ['cold', 'stream']:
            subprocess.run(['pi', '--agent-dir', root, '--no-session', '--no-tools', '--no-mcp', '--no-skills',
                            '--no-context-files', '--no-extensions', '--provider', 'betelgeuse', '--model', MODEL,
                            '--thinking', 'off', '--system-prompt', 'You are Pi, a coding assistant. Reply with one compact Rust code block only. Use a temporary variable for the sum and separate assignments. Start with 0 and 1. Print the current term before updating, using u64 integers. Print 12 terms, one per line.',
                            '-p', PROMPT], check=True, cwd=root, timeout=150, env=dict(os.environ, PI_OFFLINE='1'))
            assert (OUT / f'{label}.json').exists()
