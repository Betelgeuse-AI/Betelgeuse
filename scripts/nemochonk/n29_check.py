#!/usr/bin/env python3
"""Compare private N24-style results. Only print aggregate counts and hashes."""
import argparse
import hashlib
import json
from pathlib import Path


def fingerprint(path, expected):
    if path.stat().st_size != expected:
        raise ValueError(f'{path}: expected {expected} bytes')
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def compare(a, b, case, capture):
    left, right = [json.loads((d / (case + '.json')).read_text()) for d in (a, b)]
    if left['digest'] != right['digest'] or left['timing']['predicted_n'] != right['timing']['predicted_n']:
        raise ValueError(f'{case}: generation mismatch')
    print(case, 'generation', right['digest'])
    if case == 'warm':
        case = 'transition'
    traces = [(d / (case + '.mct')).read_bytes() for d in (a, b)]
    # MCT1, one group, 28 layers, two projections. Device split and split_sum depend on free VRAM.
    if any(len(t) <= 200 or t[:4] != b'MCT1' for t in traces) or traces[0][:140] != traces[1][:140] or traces[0][156:] != traces[1][156:]:
        raise ValueError(f'{case}: ordered trace mismatch')
    print(case, 'route bytes', len(traces[1])-200, 'whole file equal', traces[0] == traces[1])
    if capture:
        n = right['timing']['predicted_n']
        for suffix, size in (('.experts', (n-1)*28*10*(4096+768)*4), ('.logits', n*262144*4)):
            hashes = [fingerprint(Path(str(d) + suffix), size) for d in (a, b)]
            if hashes[0] != hashes[1]:
                raise ValueError(f'{case}: {suffix} mismatch')
            print(case, suffix, size, hashes[1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('cases', nargs='+')
    parser.add_argument('--capture', action='store_true', help='One short, single-request capture with n29-parity.cpp')
    args = parser.parse_args()
    if args.capture and len(args.cases) != 1:
        parser.error('use one request per capture')
    for name in args.cases:
        compare(args.baseline, args.candidate, name, args.capture)
