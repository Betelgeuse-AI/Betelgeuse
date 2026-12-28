#!/usr/bin/env python3
"""Sample one isolated N24 run. Optionally test survival of 40 cold NNS1 pairs, not served to the engine."""

import argparse
import ctypes
import mmap
import os
import subprocess
import time
from pathlib import Path

from n19_prefill_test import read_nvme_sectors


class Probe:
    pair = 3342336
    size = 40 * pair

    def __init__(self, path):
        self.file = path.open('rb')
        if self.file.read(8) != b'NNS1\x01\0\0\0' or path.stat().st_size != 4096 + 28 * 512 * self.pair:
            raise ValueError('Expected Nano NNS1 v1')
        start = path.stat().st_size - self.size
        self.mapping = mmap.mmap(self.file.fileno(), self.size, access=mmap.ACCESS_COPY, offset=start)
        self.pages = (ctypes.c_ubyte * (self.size // mmap.PAGESIZE))()
        self.mincore = ctypes.CDLL(None, use_errno=True).mincore
        if self.count():
            raise ValueError('Probe must start cold')
        before = read_nvme_sectors()[0]
        os.posix_fadvise(self.file.fileno(), start, self.size, os.POSIX_FADV_RANDOM)
        for off in range(start, start + self.size, self.pair):
            if len(os.pread(self.file.fileno(), self.pair, off)) != self.pair:
                raise ValueError('Short probe read')
        print('probe bytes, device bytes, resident pages:', self.size, read_nvme_sectors()[0] - before, self.count(), flush=True)

    def count(self):
        address = ctypes.c_char.from_buffer(self.mapping)
        if self.mincore(ctypes.byref(address), ctypes.c_size_t(self.size), self.pages):
            raise OSError(ctypes.get_errno(), 'mincore')
        return bytes(self.pages).count(b'\x01')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', type=Path)
    parser.add_argument('log', type=Path)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    c = Path('/sys/fs/cgroup' + Path('/proc/self/cgroup').read_text().strip().split('::')[1])

    def value(name):
        return int((c / ('memory.' + name)).read_text())

    if not args.command or not 0 < value('max') <= 14 * 1024**3 or value('swap.max') != 0:
        parser.error('Expected a command in a MemoryMax=14G MemorySwapMax=0 scope')
    os.umask(0o077)
    with args.log.open('x') as log:
        probe = Probe(args.probe) if args.probe else None
        with subprocess.Popen(args.command) as child:
            while True:
                stat = dict(line.split() for line in (c / 'memory.stat').read_text().splitlines())
                full = int((c / 'memory.pressure').read_text().split('total=')[-1])
                print(time.monotonic(), value('current'), stat['anon'], stat['file'], value('swap.current'), full,
                      read_nvme_sectors()[0], stat['pgscan'], value('peak'), probe.count() if probe else 0, file=log, flush=True)
                if child.poll() is not None:
                    break
                time.sleep(0.25)
            print((c / 'memory.events').read_text())
            raise SystemExit(child.returncode)


if __name__ == '__main__':
    main()
