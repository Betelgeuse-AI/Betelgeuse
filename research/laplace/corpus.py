"""Read the local N10 captures. Keep each request and its prompt history separate."""

import json
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/nemochonk'))
sys.path.insert(0, str(ROOT / 'gguf-py'))
from scripts.nemochonk.n10b_data import NCH2Dataset, load_nct1


@dataclass
class Request:
    name: str
    split: str
    ds: NCH2Dataset
    index: np.ndarray
    prompt: np.ndarray

    @property
    def ids(self):
        return self.ds.ids[self.index]


def requests(bench):
    legacy = bench / 'n10b/data/full19.nct1'
    shards = bench / 'n10e/pilot/data/shards'
    seen = set()
    for path in (legacy, shards / 'shard_0000_val.nct1', shards / 'shard_0001_test_fixed.nct1'):
        manifest = path.with_suffix('.manifest.json' if path == legacy else '.json')
        sessions = json.loads(manifest.read_text())['sessions']
        ds = NCH2Dataset(path.with_suffix('.nch2'), path, manifest)
        _, records = load_nct1(path)
        if ds.dim != 3072 or ds.n_moe != 28 or ds.nct_meta['moe_blocks'] != ds.moe_blocks.tolist():
            raise ValueError('Incompatible trace')
        for rid, session in zip(np.unique(ds.req_ids), sessions, strict=True):
            name = session['name']
            if name in {'val_reason', 'te_reason', 'te_agent'} or session.get('degenerate'):
                continue
            start = session['prompt_n']
            ix = np.flatnonzero((ds.req_ids == rid) & (ds.positions >= start))
            rec = records[records['request_id'] == rid].reshape(-1, 28)
            if (not len(ix) or len(rec) != start + len(ix) or not np.all(rec['layer'] == ds.moe_blocks)
                    or not np.all(rec['pos'] == np.arange(len(rec))[:, None])
                    or not np.array_equal(rec['ids'][start:], ds.ids[ix])
                    or not np.all(rec['token_id'][start:] == np.asarray(ds.token_ids)[ix, None])
                    or rec['ids'].max() >= 512 or (np.diff(np.sort(rec['ids']), axis=-1) == 0).any()):
                raise ValueError(f'Invalid alignment for {name}')
            key = tuple(rec['token_id'][:start, 0])
            if key in seen:
                raise ValueError('Duplicate prompt')
            seen.add(key)
            yield Request(name, session['split'], ds, ix, rec[:start].copy())


def weights(path):
    from gguf import GGUFReader
    reader = GGUFReader(path)
    shapes = {'.ffn_gate_inp.weight': (512, 3072), '.exp_probs_b.bias': (512,),
              '.ffn_pre_exp_norm.weight': (3072,), '.attn_norm.weight': (3072,)}
    tensors = {}
    for t in reader.tensors:
        for suffix, shape in shapes.items():
            if t.name.endswith(suffix):
                if t.data.dtype != np.float32 or t.data.shape != shape:
                    raise ValueError(f'Unexpected native FP32 matrix: {t.name}')
                tensors[t.name] = t.data.copy()
    return tensors


def read_adapter(bench, h, blocks):
    path = bench / f'n10c/models/full19_prev{h}moe_scale_lr.n10r'
    with path.open('rb') as f:
        header = struct.unpack('<4s7I', f.read(32))
        if header != (b'N10R', 1, 1, 3072, 64, 28, h, 0):
            raise ValueError('Unexpected N10R adapter')
        src, tgt = np.fromfile(f, '<i4', 56).reshape(2, 28)
        if not np.array_equal(tgt, blocks) or not np.array_equal(src[h:], tgt[:-h]):
            raise ValueError('Incorrect horizon')
        for _ in blocks:
            scale, shift = np.fromfile(f, '<f4', 6144).reshape(2, 3072)
            f.read(4)  # Temperature folded at export.
            down = np.fromfile(f, '<f2', 3072 * 64).astype('f').reshape(64, 3072)
            up = np.fromfile(f, '<f2', 3072 * 64).astype('f').reshape(3072, 64)
            yield scale, shift, down, up
