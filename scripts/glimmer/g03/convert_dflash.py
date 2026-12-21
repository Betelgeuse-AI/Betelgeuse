#!/usr/bin/env python3
"""Pack the Glimmer 1.5 QAD assistant without copying the target embeddings or head."""
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from convert_glimmer_fq4_g256 import gguf, map_lm_linear_name, pack_fq4_g256, set_tokenizer_from_json


def name_for(k):
    if k.startswith('layers.'):
        _, idx, suffix = k.split('.', 2)
        if suffix.endswith('.weight_packed'):
            return map_lm_linear_name('model.language_model.' + k.removesuffix('.weight_packed'))[0]
        mapped = {
            'input_layernorm.weight': 'attn_norm.weight',
            'post_attention_layernorm.weight': 'ffn_norm.weight',
            'self_attn.q_norm.weight': 'attn_q_norm.weight',
            'self_attn.k_norm.weight': 'attn_k_norm.weight',
            'attention_conv.base_kernel': 'attn_conv_base',
            'attention_conv.kernel_projection.weight': 'attn_conv_proj.weight',
            'mlp_conv.base_kernel': 'ffn_conv_base',
            'mlp_conv.kernel_projection.weight': 'ffn_conv_proj.weight',
        }[suffix]
        return f'blk.{idx}.{mapped}'
    return {
        'fc.weight_packed': 'fc.weight',
        'hidden_norm.weight': 'enc.output_norm.weight',
        'norm.weight': 'output_norm.weight',
        'candidate_selector.hidden_projection.weight': 'selector_hidden.weight',
        'candidate_selector.predecessor_codebook': 'selector_predecessor.weight',
        'candidate_selector.successor_codebook': 'selector_successor.weight',
    }[k]


def convert(target, draft, out):
    cfg = json.loads((draft/'config.json').read_text())
    tc = json.loads((target/'config.json').read_text())['text_config']
    df = cfg['dflash_config']
    if (cfg['architectures'] != ['DFlash2DraftModel'] or cfg['quantization_config']['group_size'] != 256
            or cfg['num_target_layers'] != tc['num_hidden_layers'] or cfg['vocab_size'] != tc['vocab_size']
            or cfg['hidden_size'] != tc['hidden_size'] or cfg['is_causal'] or df['mask_token_id'] != 201818):
        raise ValueError('Not the matching Glimmer assistant')
    w = gguf.GGUFWriter(str(out), arch='dflash')
    w.add_name('Glimmer-1.5-QAD-DFlash2')
    w.add_block_count(cfg['num_hidden_layers'])
    w.add_context_length(cfg['max_position_embeddings'])
    w.add_embedding_length(cfg['hidden_size'])
    w.add_feed_forward_length(cfg['intermediate_size'])
    w.add_head_count(cfg['num_attention_heads'])
    w.add_head_count_kv(cfg['num_key_value_heads'])
    w.add_key_length(cfg['head_dim'])
    w.add_value_length(cfg['head_dim'])
    w.add_layer_norm_rms_eps(cfg['rms_norm_eps'])
    w.add_rope_freq_base(cfg['rope_parameters']['rope_theta'])
    w.add_sliding_window(cfg['sliding_window'])
    w.add_sliding_window_pattern([t == 'sliding_attention' for t in cfg['layer_types']])
    w.add_causal_attention(False)
    w.add_logit_scale(1.)
    w.add_vocab_size(cfg['vocab_size'])
    set_tokenizer_from_json(w, target, tc)
    w.add_mask_token_id(df['mask_token_id'])
    w.add_block_size(df['block_size'])
    w.add_target_layers([i+1 for i in df['target_layer_ids']])
    w.add_conv_kernel_size(df['conv_kernel_size'])
    w.add_conv_group_size(df['conv_group_size'])
    w.add_selector_rank(df['selector_rank'])
    w.add_selector_top_k(df['selector_top_k'])
    file = draft/'model.safetensors'
    with file.open('rb') as f:
        length, = struct.unpack('<Q', f.read(8))
        if length > 1 << 20:
            raise ValueError('Unexpected header size')
        header = json.loads(f.read(length))
    header.pop('__metadata__', None)

    def read(key, kind):
        info = header[key]
        if info['dtype'] != kind:
            raise ValueError(key)
        dtype = {'U8': np.uint8, 'F16': np.float16, 'BF16': np.uint16}[kind]
        start, end = info['data_offsets']
        data = np.memmap(file, mode='r', dtype=dtype, offset=8+length+start, shape=tuple(info['shape']))
        if data.nbytes != end-start:
            raise ValueError(key)
        return data

    quant = gguf.GGMLQuantizationType
    entries = []
    for key, info in header.items():
        if key.endswith(('.weight_offset', '.weight_scale')):
            continue
        name = name_for(key)
        shape = tuple(info['shape'])
        if key.endswith('.weight_packed'):
            n, half = shape
            shape = n, half//128*132
            dtype, raw = np.uint8, quant.FQ4_G256
        elif len(shape) == 2:
            dtype, raw = np.uint16, quant.BF16
        else:
            dtype, raw = np.float32, quant.F32
        w.add_tensor_info(name, shape, dtype, int(np.prod(shape))*np.dtype(dtype).itemsize, raw_dtype=raw)
        entries.append((key, name, raw))
    if len(entries) != 81:
        raise ValueError('Unexpected tensor count')
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for key, name, raw in entries:
        if raw == quant.FQ4_G256:
            base = key.removesuffix('packed')
            data = pack_fq4_g256(read(key, 'U8'), read(base+'scale', 'F16'), read(base+'offset', 'F16'))
        else:
            data = read(key, 'BF16')
            if raw == quant.F32:
                data = (data.astype(np.uint32) << 16).view(np.float32)
        w.write_tensor_data(data)
    w.close()
    tensors = {t.name: t for t in gguf.GGUFReader(out).tensors}
    for key, name, raw in entries:
        t = tensors[name]
        if t.tensor_type != raw:
            raise ValueError(name)
        if raw == quant.FQ4_G256:
            base = key.removesuffix('packed')
            blocks = t.data.reshape(-1, 132)
            for suffix, part, kind in [('scale', blocks[:, :2], 'F16'), ('offset', blocks[:, 2:4], 'F16'), ('packed', blocks[:, 4:], 'U8')]:
                if not np.array_equal(part, read(base+suffix, kind).view(np.uint8).reshape(part.shape)):
                    raise ValueError(name)
        else:
            bits = t.data.view(np.uint16) if raw == quant.BF16 else (t.data.view(np.uint32) >> 16)
            if not np.array_equal(bits.ravel(), read(key, 'BF16').ravel()):
                raise ValueError(name)
    print(f'checked={len(entries)} packed={sum(r==quant.FQ4_G256 for _, _, r in entries)} bytes={out.stat().st_size} mismatches=0')


if __name__ == '__main__':
    convert(*map(Path, sys.argv[1:]))
