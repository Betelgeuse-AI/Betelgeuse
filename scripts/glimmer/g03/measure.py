#!/usr/bin/env python3
"""Run one local GPU experiment and sample whole-device and process memory."""
import ctypes as ct
import subprocess
import sys
import time
from pathlib import Path


class Memory(ct.Structure):
    _fields_ = [(k, ct.c_ulonglong) for k in ('total', 'free', 'used')]


def read_kib(path):
    return {a: int(b.split()[0]) for line in Path(path).read_text().splitlines()
            if line.endswith(' kB') for a, b in [line.split(':', 1)]}


lib = ct.CDLL('libnvidia-ml.so.1')
device, mem = ct.c_void_p(), Memory()
if lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(device)):
    raise RuntimeError('NVML initialization failed')
print('args:', *sys.argv[1:], flush=True)
p = subprocess.Popen(sys.argv[1:])
peak_gpu = peak_rss = peak_anon = 0
low_gpu = low_ram = 1 << 60
while p.poll() is None:
    if lib.nvmlDeviceGetMemoryInfo(device, ct.byref(mem)):
        p.terminate()
        raise RuntimeError('NVML sample failed')
    peak_gpu = max(peak_gpu, mem.used)
    low_gpu = min(low_gpu, mem.free)
    low_ram = min(low_ram, read_kib('/proc/meminfo')['MemAvailable'])
    try:
        stat = read_kib(f'/proc/{p.pid}/status')
    except (FileNotFoundError, ProcessLookupError):
        break
    peak_rss = max(peak_rss, stat.get('VmHWM', 0))
    peak_anon = max(peak_anon, stat.get('RssAnon', 0))
    time.sleep(.025)
print(f'sampled_gpu_peak_mib={peak_gpu/2**20:.2f} free_min_mib={low_gpu/2**20:.2f} '
      f'rss_hwm_mib={peak_rss/1024:.2f} anon_peak_mib={peak_anon/1024:.2f} '
      f'available_min_mib={low_ram/1024:.2f} exit={p.wait()}')
if not p.returncode and (low_gpu < 128*2**20 or low_ram < 2560*1024):
    sys.exit('Disqualify run: less than 128 MiB GPU or 2.5 GiB available RAM headroom')
sys.exit(p.returncode)
