#!/usr/bin/env python3
"""Convert TensorFold NemoChonk-Nano-95B-A7B-DFlash2 safetensors to GGUF (arch=dflash).

Copies tokenizer metadata verbatim from the target NemoChonk GGUF without
duplicating target token embeddings or output projection weights.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))
import gguf


def name_for(k: str) -> str:
    if k.startswith("layers."):
        _, idx, suffix = k.split(".", 2)
        mapped = {
            "input_layernorm.weight": "attn_norm.weight",
            "post_attention_layernorm.weight": "ffn_norm.weight",
            "self_attn.q_norm.weight": "attn_q_norm.weight",
            "self_attn.k_norm.weight": "attn_k_norm.weight",
            "self_attn.q_proj.weight": "attn_q.weight",
            "self_attn.k_proj.weight": "attn_k.weight",
            "self_attn.v_proj.weight": "attn_v.weight",
            "self_attn.o_proj.weight": "attn_output.weight",
            "mlp.gate_proj.weight": "ffn_gate.weight",
            "mlp.up_proj.weight": "ffn_up.weight",
            "mlp.down_proj.weight": "ffn_down.weight",
            "attention_conv.base_kernel": "attn_conv_base",
            "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
            "mlp_conv.base_kernel": "ffn_conv_base",
            "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
        }[suffix]
        return f"blk.{idx}.{mapped}"
    return {
        "fc.weight": "fc.weight",
        "hidden_norm.weight": "enc.output_norm.weight",
        "norm.weight": "output_norm.weight",
        "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
        "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
        "candidate_selector.successor_codebook": "selector_successor.weight",
    }[k]


def copy_tokenizer_from_gguf(writer: gguf.GGUFWriter, target_gguf: Path) -> None:
    reader = gguf.GGUFReader(str(target_gguf), "r")
    fields = reader.fields

    def get_val(key: str):
        return fields[key].contents()

    writer.add_tokenizer_model(get_val("tokenizer.ggml.model"))
    if "tokenizer.ggml.pre" in fields:
        writer.add_tokenizer_pre(get_val("tokenizer.ggml.pre"))

    tokens = get_val("tokenizer.ggml.tokens")
    scores = get_val("tokenizer.ggml.scores")
    toktypes = get_val("tokenizer.ggml.token_type")
    writer.add_token_list(tokens)
    writer.add_token_scores(scores)
    writer.add_token_types(toktypes)

    if "tokenizer.ggml.merges" in fields:
        writer.add_token_merges(get_val("tokenizer.ggml.merges"))
    if "tokenizer.ggml.bos_token_id" in fields:
        writer.add_bos_token_id(int(get_val("tokenizer.ggml.bos_token_id")))
    if "tokenizer.ggml.eos_token_id" in fields:
        writer.add_eos_token_id(int(get_val("tokenizer.ggml.eos_token_id")))
    if "tokenizer.ggml.unknown_token_id" in fields:
        writer.add_unk_token_id(int(get_val("tokenizer.ggml.unknown_token_id")))
    if "tokenizer.ggml.padding_token_id" in fields:
        writer.add_pad_token_id(int(get_val("tokenizer.ggml.padding_token_id")))
    if "tokenizer.ggml.add_bos_token" in fields:
        writer.add_add_bos_token(bool(get_val("tokenizer.ggml.add_bos_token")))
    if "tokenizer.ggml.add_eos_token" in fields:
        writer.add_add_eos_token(bool(get_val("tokenizer.ggml.add_eos_token")))
    if "tokenizer.chat_template" in fields:
        writer.add_chat_template(get_val("tokenizer.chat_template"))

    tgt_vocab = int(get_val("nemochonk.vocab_size"))
    if len(tokens) != tgt_vocab:
        raise ValueError(f"Target vocab mismatch: len(tokens)={len(tokens)} vs {tgt_vocab}")
    tgt_layers = int(get_val("nemochonk.block_count"))
    tgt_embd = int(get_val("nemochonk.embedding_length"))
    return tgt_vocab, tgt_layers, tgt_embd


def convert(target_gguf: Path, draft_dir: Path, out_path: Path, norm_f32: bool = True) -> None:
    cfg = json.loads((draft_dir / "config.json").read_text())
    df = cfg["dflash_config"]
    if cfg["architectures"] != ["DFlash2DraftModel"]:
        raise ValueError(f"Unexpected architectures: {cfg['architectures']}")
    if cfg.get("is_causal", True):
        raise ValueError("Expected non-causal DFlash2 draft model")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(out_path), arch="dflash")
    w.add_name("NemoChonk-Nano-95B-A7B-DFlash2")
    w.add_block_count(cfg["num_hidden_layers"])
    w.add_context_length(cfg["max_position_embeddings"])
    w.add_embedding_length(cfg["hidden_size"])
    w.add_feed_forward_length(cfg["intermediate_size"])
    w.add_head_count(cfg["num_attention_heads"])
    w.add_head_count_kv(cfg["num_key_value_heads"])
    w.add_key_length(cfg["head_dim"])
    w.add_value_length(cfg["head_dim"])
    w.add_layer_norm_rms_eps(cfg["rms_norm_eps"])

    rope_theta = cfg.get("rope_parameters", {}).get("rope_theta", cfg.get("rope_theta", 10000.0))
    w.add_rope_freq_base(float(rope_theta))

    no_rope = set(cfg.get("no_rope_layers", []))
    rope_pattern = [i not in no_rope for i in range(cfg["num_hidden_layers"])]
    w.add_rope_pattern(rope_pattern)

    if cfg.get("use_sliding_window", False) and cfg.get("sliding_window"):
        w.add_sliding_window(int(cfg["sliding_window"]))
        layer_types = cfg.get("layer_types", [])
        w.add_sliding_window_pattern([t == "sliding_attention" for t in layer_types])

    w.add_causal_attention(False)
    w.add_vocab_size(cfg["vocab_size"])

    tgt_vocab, tgt_layers, tgt_embd = copy_tokenizer_from_gguf(w, target_gguf)
    if (cfg["vocab_size"] != tgt_vocab or cfg["num_target_layers"] != tgt_layers
            or cfg["hidden_size"] != tgt_embd):
        raise ValueError(
            f"Target mismatch: cfg=({cfg['vocab_size']},{cfg['num_target_layers']},{cfg['hidden_size']}) "
            f"tgt=({tgt_vocab},{tgt_layers},{tgt_embd})"
        )

    w.add_mask_token_id(int(df["mask_token_id"]))
    w.add_block_size(int(df["block_size"]))
    # extract_layer_ids uses +1 convention: post-block i == input to layer i+1 (40 == final readout)
    w.add_target_layers([int(i) + 1 for i in df["target_layer_ids"]])
    w.add_conv_kernel_size(int(df["conv_kernel_size"]))
    w.add_conv_group_size(int(df["conv_group_size"]))
    w.add_selector_rank(int(df["selector_rank"]))
    w.add_selector_top_k(int(df["selector_top_k"]))

    # Record file type as MOSTLY_BF16 (32)
    w.add_file_type(32)

    st_path = draft_dir / "model.safetensors"
    with st_path.open("rb") as f:
        hdr_len, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hdr_len).decode("utf-8"))
    header.pop("__metadata__", None)

    def read_bf16(key: str, shape: tuple[int, ...]) -> np.ndarray:
        info = header[key]
        if info["dtype"] != "BF16":
            raise ValueError(f"{key}: expected BF16, got {info['dtype']}")
        s, e = info["data_offsets"]
        arr = np.memmap(st_path, mode="r", dtype=np.uint16, offset=8 + hdr_len + s, shape=shape)
        if arr.nbytes != e - s:
            raise ValueError(f"{key}: size mismatch")
        return arr

    quant = gguf.GGMLQuantizationType
    entries = []
    for key in sorted(header.keys()):
        info = header[key]
        name = name_for(key)
        shape = tuple(info["shape"])
        if len(shape) == 2:
            dtype, raw = np.uint16, quant.BF16
        else:
            # Store 1D norms and 3D conv base kernels as F32 for exact arithmetic
            dtype, raw = (np.float32, quant.F32) if norm_f32 else (np.uint16, quant.BF16)
        # Note: gguf-py writes shape reversed automatically when passing numpy array shape
        n_bytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        w.add_tensor_info(name, shape, dtype, n_bytes, raw_dtype=raw)
        entries.append((key, name, shape, raw))

    if len(entries) != 81:
        raise ValueError(f"Expected 81 tensors, got {len(entries)}")

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for key, name, shape, raw in entries:
        src = read_bf16(key, shape)
        if raw == quant.F32:
            data = (src.astype(np.uint32) << 16).view(np.float32)
        else:
            data = src
        w.write_tensor_data(data)
    w.close()

    # Round-trip byte check against safetensors
    r = gguf.GGUFReader(str(out_path), "r")
    tensors = {t.name: t for t in r.tensors}
    assert len(tensors) == 81, f"Expected 81 tensors in GGUF, got {len(tensors)}"
    for key, name, shape, raw in entries:
        t = tensors[name]
        assert t.tensor_type == raw, f"{name}: type mismatch {t.tensor_type} vs {raw}"
        src = read_bf16(key, shape)
        bits = t.data.view(np.uint16) if raw == quant.BF16 else (t.data.view(np.uint32) >> 16).astype(np.uint16)
        assert np.array_equal(bits.ravel(), src.ravel()), f"{name}: data mismatch"

    print(f"OK: {out_path} tensors={len(entries)} bytes={out_path.stat().st_size} rope_pattern={rope_pattern} mismatches=0")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(f"Usage: {sys.argv[0]} <target.gguf> <draft_dir> <out.gguf>", file=sys.stderr)
        sys.exit(2)
    convert(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
