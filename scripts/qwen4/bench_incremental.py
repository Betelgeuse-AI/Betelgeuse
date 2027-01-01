#!/usr/bin/env python3
"""Measure real incremental prefill against an idle single-slot local bel-server."""

import argparse
import json
import time
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()

    def post(endpoint, body):
        request = urllib.request.Request(f'http://127.0.0.1:{args.port}/{endpoint}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.load(response)

    root = Path(__file__).resolve().parents[2]
    text = ''.join((root / name).read_text() for name in ['docs/build.md', 'docs/models.md', 'tools/server/README.md'])
    ids = post('tokenize', {'content': text, 'add_special': True})['tokens']
    if not ids:
        raise RuntimeError('Empty document corpus')
    ids *= 70000 // len(ids) + 1
    print('cached,new,prompt_ms,wall_ms,prompt_tps,wall_tps')
    end = 0
    for delta in [4096] + [128, 512, 1024, 2048, 4096, 8192, 16384] * 2:
        end += delta
        start = time.monotonic()
        result = post('completion', {'prompt': ids[:end], 'id_slot': 0, 'cache_prompt': True, 'temperature': 0,
                                     'seed': 42, 'n_predict': 1, 'ignore_eos': True})
        wall = (time.monotonic() - start) * 1000
        timings = result['timings']
        new, cached, ms = timings['prompt_n'], timings['cache_n'], timings['prompt_ms']
        if new != delta or cached != end - delta or ms <= 0:
            raise RuntimeError(f'Expected {end - delta} cached + {delta} new, got {cached} + {new} in {ms} ms. Use an empty slot.')
        print(f'{cached},{new},{ms:.2f},{wall:.2f},{1000 * new / ms:.1f},{1000 * new / wall:.1f}', flush=True)


if __name__ == '__main__':
    main()
