"""Single-slot Nano append benchmark. Keep generated content in memory and never run it."""
import argparse
import ast
import collections
import hashlib
import json
import re
import statistics
import time
from pathlib import Path

import requests

from n19_prefill_test import read_nvme_sectors


def inspect_response(text):
    # The tools only inspect text. No generated code, paths or commands are executed.
    fences = re.findall(r'```(?:python|py|json)?\s*\n(.*?)```', text, re.S)
    result = {'words': len(text.split()), 'blocks': len(fences)}
    for block in fences[:4]:
        try:
            tree = ast.parse(block)
            calls = collections.Counter(type(node).__name__ for node in ast.walk(tree))
            result['syntax'] = {k: calls[k] for k in ('FunctionDef', 'ClassDef', 'Call', 'Assert')}
        except (SyntaxError, ValueError, RecursionError) as error:
            result['error_line'] = getattr(error, 'lineno', None)
        try:
            obj = json.loads(block)
            result['json_type'] = type(obj).__name__
        except (ValueError, RecursionError):
            pass
    return json.dumps(result, sort_keys=True)


TASKS = [
    'Build a Python library for recording the position, battery and depth of 30 ocean survey drones. Start with complete, typed code in a fenced python block and include a long unit test suite.',
    'Use that report. Design the time synchronization and outlier rejection algorithm for this same fleet. Reason through numerical examples, complexity, and failure modes in detail.',
    'Now write a long magazine feature about a week at sea with the fleet and its operators. Use vivid scenes and an accurate account of how the measurements work.',
    'Now create a structured mission plan. Start with a fenced json block containing an array with a detailed record for every drone, including an ordered list of dive waypoints and an abort condition.',
    'Implement the visualization of this mission as a complete Blender 4.5 Python script. Include animated vehicles, paths, water, a camera rig, and programmable materials. Start with a fenced python block.',
    'Review the Blender implementation using the tool result. Provide a complete corrected addon in Python with operator registration, animation keyframes and a panel for selecting mission paths.',
    'Write the production handoff for this addon. Include comprehensive fixture generation, a headless render test and troubleshooting for empty paths and incorrect coordinates.',
]


def run(out, port, limit=512):
    url = f'http://127.0.0.1:{port}'
    prefix = []
    text = ''
    for i, task in enumerate(TASKS):
        start = '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]' if not i else ''
        feedback = 'Local inspection tool result: ' + inspect_response(text) + '\n' if i else ''
        turn = start + '[INST]' + feedback + task + '[/INST]'
        resp = requests.post(url + '/tokenize', json=dict(content=turn, add_special=not i, parse_special=True), timeout=30)
        resp.raise_for_status()
        tokens = resp.json()['tokens']
        n = min(limit, 4095 - len(prefix) - len(tokens))
        if n < 128:
            break
        body = dict(id_slot=0, prompt=prefix + tokens, n_predict=n, temperature=0., seed=42,
                    cache_prompt=True, ignore_eos=False, return_tokens=True, stream=True)
        ids, pieces, times, sectors = [], [], [], []
        initial = read_nvme_sectors()[0]
        begin = time.monotonic()
        timing = None
        with requests.post(url + '/completion', json=body, stream=True, timeout=600) as response:
            response.raise_for_status()
            for line in response.iter_lines(chunk_size=1):
                if not line.startswith(b'data: '):
                    continue
                msg = json.loads(line[6:])
                if msg['stop']:
                    timing = msg['timings']
                    break
                times.append(time.monotonic())
                sectors.append(read_nvme_sectors()[0])
                ids.extend(msg['tokens'])
                pieces.append(msg['content'])
        if timing is None or timing['predicted_n'] != len(ids) or len(times) != len(ids) or len(ids) < 2:
            raise RuntimeError('Incomplete streamed token sequence')
        if i and timing['cache_n'] < len(prefix) - 1:
            raise RuntimeError('Prompt append failed to reuse the previous context')
        text = ''.join(pieces)
        prefix.extend(tokens)
        prefix.extend(ids)
        stats = dict(turn=i, prompt=len(tokens), prev=len(prefix)-len(tokens)-len(ids), n=len(ids),
                     cache=timing['cache_n'], prompt_n=timing['prompt_n'], ttft=times[0]-begin,
                     ttft_mb=(sectors[0]-initial)/1e6, digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        for k, lo, hi in [('all', 0, len(ids)-1), ('early', 0, min(64, len(ids)-1)), ('late', 127, len(ids)-1)]:
            if hi > lo:
                stats[k] = dict(tps=(hi-lo)/(times[hi]-times[lo]), mb=(sectors[hi]-sectors[lo])/1e6/(hi-lo))
        if len(ids) > 65:
            stats['p10'] = statistics.quantiles([64/(t-times[j]) for j, t in enumerate(times[64:])], n=10, method='inclusive')[0]
        print(json.dumps(stats), flush=True)
        with (out / f'turn{i}.json').open('x') as f:
            json.dump(dict(**stats, times=times, sectors=sectors), f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--port', type=int, default=18452)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    run(args.out, args.port)
