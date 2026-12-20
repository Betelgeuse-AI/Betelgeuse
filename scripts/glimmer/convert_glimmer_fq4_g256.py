#!/usr/bin/env python3
"""Bit-preserving streaming converter for Muse-Glimmer-1.5-30B-INT4 to GGUF (FQ4_G256, 4.125 bpw).

Preserves exact original fractional_q4 uint4 packed codes, fp16 scales, and fp16 fractional offsets
without requantization or BF16 expansion. Permutes q_proj/k_proj rows (axis 0) to invert HF rotate_half.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf  # noqa: E402


def unpermute_rows_np(arr: np.ndarray, n_heads: int) -> np.ndarray:
    """Invert transformers _permute_for_rope along axis 0: [n_heads, 2, hd/2, ...] -> [n_heads, hd/2, 2, ...]."""
    d0 = arr.shape[0]
    rest = arr.shape[1:]
    return arr.reshape((n_heads, 2, d0 // n_heads // 2) + rest).transpose((0, 2, 1) + tuple(range(3, 3 + len(rest)))).reshape((d0,) + rest)


def pack_fq4_g256(packed_u8: np.ndarray, scale_f16: np.ndarray, offset_f16: np.ndarray) -> np.ndarray:
    """Pack [N, K/2] u8 + [N, K/256] f16 scale + [N, K/256] f16 offset into [N, K/256, 132] uint8."""
    n, k_half = packed_u8.shape
    assert k_half % 128 == 0, f"K/2={k_half} not divisible by 128"
    nb = k_half // 128
    assert scale_f16.shape == (n, nb) and offset_f16.shape == (n, nb)
    out = np.empty((n, nb, 132), dtype=np.uint8)
    out[:, :, 0:2] = scale_f16.view(np.uint8).reshape(n, nb, 2)
    out[:, :, 2:4] = offset_f16.view(np.uint8).reshape(n, nb, 2)
    out[:, :, 4:132] = packed_u8.reshape(n, nb, 128)
    return out


def map_lm_norm_name(hf_prefix: str) -> str:
    if hf_prefix == "model.language_model.norm":
        return "output_norm.weight"
    parts = hf_prefix.split(".")
    # model.language_model.layers.{i}.{norm_name}
    bid = int(parts[3])
    nn = parts[4]
    if nn == "input_layernorm":
        return f"blk.{bid}.attn_norm.weight"
    if nn == "post_attention_layernorm":
        return f"blk.{bid}.post_attention_norm.weight"
    if nn == "pre_feedforward_layernorm":
        return f"blk.{bid}.ffn_norm.weight"
    if nn == "post_feedforward_layernorm":
        return f"blk.{bid}.post_ffw_norm.weight"
    raise ValueError(f"Unexpected norm name: {hf_prefix}")


def map_lm_linear_name(hf_prefix: str) -> tuple[str, int | None, str]:
    if hf_prefix == "model.language_model.embed_tokens":
        return "token_embd.weight", None, "embd"
    if hf_prefix == "lm_head":
        return "output.weight", None, "head"
    parts = hf_prefix.split(".")
    bid = int(parts[3])
    sub = parts[4]
    proj = parts[5]
    if sub == "self_attn":
        m = {
            "q_proj": "attn_q",
            "k_proj": "attn_k",
            "v_proj": "attn_v",
            "gate_proj": "attn_gate",
            "o_proj": "attn_output",
        }[proj]
        return f"blk.{bid}.{m}.weight", bid, proj
    if sub == "mlp":
        m = {"gate_proj": "ffn_gate", "up_proj": "ffn_up", "down_proj": "ffn_down"}[proj]
        return f"blk.{bid}.{m}.weight", bid, proj
    raise ValueError(f"Unexpected linear name: {hf_prefix}")


def set_tokenizer_from_json(w: gguf.GGUFWriter, model_dir: Path, text_cfg: dict) -> None:
    tok_json = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    tok_cfg = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    vocab_map = tok_json["model"]["vocab"]
    n_vocab = int(text_cfg["vocab_size"])
    tokens = [""] * n_vocab
    scores = [0.0] * n_vocab
    tok_types = [gguf.TokenType.NORMAL] * n_vocab
    for tok_str, tid in vocab_map.items():
        if tid < n_vocab:
            tokens[tid] = tok_str
    # Mark added/special tokens from tokenizer.json
    special_set = set()
    for at in tok_json.get("added_tokens", []):
        tid = int(at["id"])
        if tid < n_vocab:
            tokens[tid] = at["content"]
            if at.get("special", False):
                tok_types[tid] = gguf.TokenType.CONTROL
                special_set.add(tid)
            else:
                tok_types[tid] = gguf.TokenType.USER_DEFINED
    for i in range(n_vocab):
        if tokens[i] == "":
            tokens[i] = f"[UNUSED_{i}]"
            tok_types[i] = gguf.TokenType.UNUSED
    merges_raw = tok_json["model"].get("merges", [])
    merges = [" ".join(m) if isinstance(m, list) else m for m in merges_raw]

    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("llama-bpe")
    w.add_token_list(tokens)
    w.add_token_scores(scores)
    w.add_token_types(tok_types)
    if merges:
        w.add_token_merges(merges)
    w.add_bos_token_id(int(text_cfg["bos_token_id"]))
    w.add_eos_token_id(int(text_cfg["eos_token_id"]))
    w.add_pad_token_id(int(text_cfg["pad_token_id"]))
    w.add_add_bos_token(True)
    eot_id = vocab_map.get("<|eot|>")
    if eot_id is None:
        for at in tok_json.get("added_tokens", []):
            if at["content"] == "<|eot|>":
                eot_id = int(at["id"])
                break
    if eot_id is not None:
        w.add_eot_token_id(int(eot_id))
    chat_tmpl_p = model_dir / "chat_template.jinja"
    if chat_tmpl_p.exists():
        w.add_chat_template(chat_tmpl_p.read_text(encoding="utf-8"))
    if isinstance(tok_cfg.get("add_bos_token"), bool):
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path.home() / "Models/Muse-Glimmer-1.5-30B-INT4")
    ap.add_argument("--out", type=Path, default=Path.home() / "Models/Muse-Glimmer-1.5-30B-FQ4-G256.gguf")
    ap.add_argument("--verify-blocks", type=int, default=32)
    args = ap.parse_args()

    t0 = time.monotonic()
    cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg["text_config"]
    wm = json.loads((args.model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    lm_shards = sorted(set(sh for k, sh in wm.items() if k.startswith("model.language_model.") or k.startswith("lm_head.")))

    shard_headers = {}
    shard_bases = {}
    for sh in lm_shards:
        with open(args.model_dir / sh, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            shard_headers[sh] = json.loads(f.read(hlen))
            shard_bases[sh] = 8 + hlen

    def read_np(name: str, np_dtype) -> np.ndarray:
        sh = wm[name]
        info = shard_headers[sh][name]
        o0, o1 = info["data_offsets"]
        with open(args.model_dir / sh, "rb") as f:
            f.seek(shard_bases[sh] + o0)
            raw = f.read(o1 - o0)
        return np.frombuffer(raw, dtype=np_dtype).reshape(info["shape"]).copy()

    w = gguf.GGUFWriter(str(args.out), arch="muse-glimmer")
    w.add_name("Muse-Glimmer-1.5-30B-INT4")
    w.add_file_type(gguf.LlamaFileType.GUESSED)
    w.add_block_count(int(tc["num_hidden_layers"]))
    w.add_context_length(int(tc["max_position_embeddings"]))
    w.add_embedding_length(int(tc["hidden_size"]))
    w.add_feed_forward_length(int(tc["intermediate_size"]))
    w.add_head_count(int(tc["num_attention_heads"]))
    w.add_head_count_kv(int(tc["num_key_value_heads"]))
    w.add_key_length(int(tc["head_dim"]))
    w.add_value_length(int(tc["head_dim"]))
    w.add_layer_norm_rms_eps(float(tc["rms_norm_eps"]))
    w.add_rope_freq_base(float(tc["rope_parameters"]["rope_theta"]))
    w.add_final_logit_softcapping(float(tc["final_logit_softcapping"]))
    w.add_logit_scale(float(tc["output_multiplier"]))
    w.add_sliding_window(int(tc["sliding_window"]))
    w.add_sliding_window_pattern([t == "sliding_attention" for t in tc["layer_types"]])
    w.add_vocab_size(int(tc["vocab_size"]))
    set_tokenizer_from_json(w, args.model_dir, tc)

    # Collect tensor descriptors first so GGUFWriter writes header, then stream exact bytes via lazy/direct write.
    packed_prefixes = sorted(
        k[: -len(".weight_packed")]
        for k in wm
        if (k.startswith("model.language_model.") or k.startswith("lm_head.")) and k.endswith(".weight_packed")
    )
    norm_keys = sorted(
        k for k in wm
        if (k.startswith("model.language_model.") or k.startswith("lm_head.")) and k.endswith("norm.weight")
    )

    n_heads = int(tc["num_attention_heads"])
    n_kv = int(tc["num_key_value_heads"])
    head_dim = int(tc["head_dim"])
    q_scale = float(tc["qk_scale_factor"])

    # Register all tensors with exact shapes and raw byte sizes.
    # For quantized tensors: GGUF logical shape is reversed [K, N], stored as raw uint8 buffer with FQ4_G256 type.
    entries = []
    for k in norm_keys:
        gname = map_lm_norm_name(k[: -len(".weight")])
        sh_shape = shard_headers[wm[k]][k]["shape"]
        n_el = int(sh_shape[0])
        w.add_tensor_info(gname, (n_el,), np.float32, n_el * 4, raw_dtype=gguf.GGMLQuantizationType.F32)
        entries.append(("norm", k, gname))

    for bid in range(int(tc["num_hidden_layers"])):
        qn = f"blk.{bid}.attn_q_norm.weight"
        kn = f"blk.{bid}.attn_k_norm.weight"
        w.add_tensor_info(qn, (head_dim,), np.float32, head_dim * 4, raw_dtype=gguf.GGMLQuantizationType.F32)
        w.add_tensor_info(kn, (head_dim,), np.float32, head_dim * 4, raw_dtype=gguf.GGMLQuantizationType.F32)
        entries.append(("qnorm", bid, qn))
        entries.append(("knorm", bid, kn))

    for pfx in packed_prefixes:
        gname, bid, proj = map_lm_linear_name(pfx)
        p_shape = shard_headers[wm[pfx + ".weight_packed"]][pfx + ".weight_packed"]["shape"]
        n, k_half = int(p_shape[0]), int(p_shape[1])
        k = k_half * 2
        nbytes = n * (k // 256) * 132
        w.add_tensor_info(gname, (n, (k // 256) * 132), np.uint8, nbytes, raw_dtype=gguf.GGMLQuantizationType.FQ4_G256)
        entries.append(("fq4", (pfx, bid, proj), gname))

    print(f"[convert] writing header for {len(entries)} tensors -> {args.out}", flush=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()

    checked = 0
    for idx_e, (kind, payload, gname) in enumerate(entries):
        if kind == "norm":
            raw_u16 = read_np(payload, np.uint16)
            f32 = (raw_u16.astype(np.uint32) << 16).view(np.float32)
            if payload.endswith("layernorm.weight"):
                f32 = f32 + np.float32(1.0)
            w.write_tensor_data(f32.astype(np.float32, copy=False))
        elif kind == "qnorm":
            w.write_tensor_data(np.full((head_dim,), q_scale, dtype=np.float32))
        elif kind == "knorm":
            w.write_tensor_data(np.ones((head_dim,), dtype=np.float32))
        else:
            pfx, bid, proj = payload
            pk = read_np(pfx + ".weight_packed", np.uint8)
            sc = read_np(pfx + ".weight_scale", np.float16)
            of = read_np(pfx + ".weight_offset", np.float16)
            if proj == "q_proj":
                pk = unpermute_rows_np(pk, n_heads)
                sc = unpermute_rows_np(sc, n_heads)
                of = unpermute_rows_np(of, n_heads)
            elif proj == "k_proj":
                pk = unpermute_rows_np(pk, n_kv)
                sc = unpermute_rows_np(sc, n_kv)
                of = unpermute_rows_np(of, n_kv)
            packed_blk = pack_fq4_g256(pk, sc, of)
            if checked < args.verify_blocks:
                # Verify exact round-trip of first row block 0 against original formula.
                b0 = packed_blk[0, 0]
                d_rt = b0[0:2].view(np.float16)[0]
                o_rt = b0[2:4].view(np.float16)[0]
                q_rt = b0[4:132]
                assert d_rt.view(np.uint16) == sc[0, 0].view(np.uint16)
                assert o_rt.view(np.uint16) == of[0, 0].view(np.uint16)
                assert np.array_equal(q_rt, pk[0, :128])
                checked += 1
            w.write_tensor_data(packed_blk)
            if (idx_e + 1) % 50 == 0:
                print(f"  wrote {idx_e+1}/{len(entries)} tensors ({time.monotonic()-t0:.1f}s)", flush=True)

    w.close()
    sz = args.out.stat().st_size
    print(f"[convert] DONE in {time.monotonic()-t0:.1f}s -> {args.out} ({sz:,} B = {sz/1024**3:.4f} GiB), verified {checked} blocks bit-exact", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
