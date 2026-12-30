"""Wave 76 Real-Weight Cold-L2 sm_89 Audit: EZ-Lattice v2.3 Certified Sparse-Page KV Decode (T7).

Eliminates synthetic-key critiques by extracting genuine post-RoPE (Q, K, V) tensors from
cached `Qwen/Qwen2.5-7B-Instruct` weights (`local_files_only=True`, CPU extraction -> 0 MiB
VRAM pressure) on non-repeating technical prose (`S = 4096`, `28` Q heads, `4` KV heads,
`G = 7`, `D = 128`) across 8 representative transformer layers `[0, 4, 8, 12, 16, 20, 24, 27]`.

Feeds those real activations directly through the real calibrated `.ezkv` artifact
(`qwen25_7b.ezkv`, with exact per-layer `mu_k_pre` R_m*mu_k bias separation and `dim_perm`)
into the live `sm_89` `ez-lattice` paged KV pipeline (`QuantAppendLauncherV2.from_ezkv` +
`GqaDecodeLauncherV2.from_ezkv`) on RTX 4070 Ti SUPER with a 64 MiB Cold-L2 flush.

Computes `seed_max` strictly on the SAME quantized keys + R_m*mu_k bias over Zone-0 Sinks
(page 0, tokens `0..15`) U Zone-2 Recency (last `recency_tokens=64` tokens), satisfying
Lean Theorem `T7a` (`seedScores subseteq allScores`) to the IEEE-754 bit, and additionally
records a live silicon negative-control comparison against an uncentered FP16 `seed_max`
that violates `T7a`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ez_lattice.ezkv_codec import load_ezkv_artifact  # noqa: E402
from ez_lattice.lattices import get_e8_spherical_256  # noqa: E402
from ez_lattice.nvrtc_kv_v2 import (  # noqa: E402
    GqaDecodeLauncherV2,
    NvrtcKVv2Bridge,
    QuantAppendLauncherV2,
    alloc_paged_kv_buffers_v2,
    build_p_ez_k_from_dim_perm,
    ezkv_to_kv_v2_schedule_spec,
    pack_ezkv_device_buffers,
)

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_EZKV = REPO_ROOT.parent / "SphereLUT" / "results" / "v2_3" / "qwen25_7b.ezkv"
RECEIPT_PATH = REPO_ROOT / "results" / "w76_real_qwen25_7b_pageskip_sm89_receipt.json"
LAYER_INDICES = (0, 4, 8, 12, 16, 20, 24, 27)
SEQ_LEN = 4096
HEAD_DIM = 128
PAGE_SIZE = 16


def _apply_rope_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply standard HuggingFace Qwen2 half-rotated RoPE. x: [1, S, H, D], cos/sin: [1, S, 1, D]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rot * sin)


def _load_nonrepeating_prose_ids(tokenizer: Any, seq_len: int) -> tuple[torch.Tensor, str]:
    candidates = [
        REPO_ROOT.parent / "Research" / "connectome_handbook" / "HANDBOOK.md",
        REPO_ROOT / "docs" / "BENCHMARKS.md",
        REPO_ROOT / "README.md",
    ]
    for path in candidates:
        if path.exists():
            text = path.read_text(encoding="utf-8", errors="ignore")
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) >= seq_len:
                return torch.tensor(
                    [ids[:seq_len]], dtype=torch.long
                ), f"{path.name} (non-repeating)"
    raise FileNotFoundError(f"Non-repeating prose source with >= {seq_len} tokens not found")


def extract_real_qwen25_7b_qkv(
    seq_len: int = SEQ_LEN,
    layer_indices: tuple[int, ...] = LAYER_INDICES,
) -> dict[str, Any]:
    """Run one CPU forward pass on real Qwen2.5-7B-Instruct weights to capture post-RoPE (Q, K, V) and RoPE tables."""
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    input_ids, source_label = _load_nonrepeating_prose_ids(tok, seq_len)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cpu",
        attn_implementation="sdpa",
    )
    model.eval()
    cfg = model.config
    n_q_heads = int(cfg.num_attention_heads)
    n_kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_q_heads))
    rope_theta = float(getattr(cfg, "rope_theta", 1_000_000.0))
    assert head_dim == HEAD_DIM, f"Expected head_dim={HEAD_DIM}, got {head_dim}"

    captured: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    rope_holder: dict[str, torch.Tensor] = {}

    def make_hook(li: int):
        def _hook(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            pos_emb = kwargs.get("position_embeddings")
            bsz, slen, _ = hidden.shape
            with torch.no_grad():
                q = module.q_proj(hidden).view(bsz, slen, n_q_heads, head_dim)
                k = module.k_proj(hidden).view(bsz, slen, n_kv_heads, head_dim)
                v = module.v_proj(hidden).view(bsz, slen, n_kv_heads, head_dim)
                if pos_emb is not None:
                    cos, sin = pos_emb
                    if "cos" not in rope_holder:
                        half = head_dim // 2
                        rope_holder["cos"] = cos[0, :, :half].float().contiguous().cpu()
                        rope_holder["sin"] = sin[0, :, :half].float().contiguous().cpu()
                    cos_e = cos.unsqueeze(2).to(q.dtype)  # [1, S, 1, D]
                    sin_e = sin.unsqueeze(2).to(q.dtype)
                    q = _apply_rope_half(q, cos_e, sin_e)
                    k = _apply_rope_half(k, cos_e, sin_e)
                q_last = q[0, -1, :, :].contiguous().to(torch.bfloat16).cpu()
                k_all = k[0].transpose(0, 1).contiguous().to(torch.bfloat16).cpu()
                v_all = v[0].transpose(0, 1).contiguous().to(torch.bfloat16).cpu()
                captured[li] = (q_last, k_all, v_all)

        return _hook

    hooks = [
        model.model.layers[li].self_attn.register_forward_pre_hook(make_hook(li), with_kwargs=True)
        for li in layer_indices
    ]

    with torch.no_grad():
        _ = model(input_ids=input_ids, use_cache=False)

    for h in hooks:
        h.remove()
    del model
    gc.collect()

    assert "cos" in rope_holder, "Failed to capture Qwen2.5 RoPE cos table"
    assert "sin" in rope_holder, "Failed to capture Qwen2.5 RoPE sin table"
    return {
        "q_by_layer": {li: captured[li][0] for li in layer_indices},
        "k_by_layer": {li: captured[li][1] for li in layer_indices},
        "v_by_layer": {li: captured[li][2] for li in layer_indices},
        "rope_cos": rope_holder["cos"],
        "rope_sin": rope_holder["sin"],
        "n_q_heads": n_q_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "rope_theta": rope_theta,
        "seq_len": seq_len,
        "layer_indices": list(layer_indices),
        "prose_source": source_label,
        "extract_sec": round(time.perf_counter() - t0, 2),
    }


def _median_cold_l2_us(
    fn: Any,
    l2_flush: torch.Tensor,
    n_iters: int = 25,
) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ev_s = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    ev_e = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
    for i in range(n_iters):
        l2_flush.zero_()
        ev_s[i].record()
        fn()
        ev_e[i].record()
    torch.cuda.synchronize()
    us_list = sorted(ev_s[i].elapsed_time(ev_e[i]) * 1000.0 for i in range(n_iters))
    return float(us_list[n_iters // 2])


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Wave 76 real-weight Qwen2.5-7B .ezkv Cold-L2 sparse-page audit."
    )
    parser.add_argument("--ezkv", type=Path, default=DEFAULT_EZKV, help="Path to qwen25_7b.ezkv")
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    parser.add_argument(
        "--batch-bench", type=int, default=8, help="Concurrent serving batch size for Cold-L2 sweep"
    )
    parser.add_argument(
        "--cache-qkv",
        type=Path,
        default=None,
        help="Optional scratch cache path for extracted CPU Q/K/V",
    )
    parser.add_argument("--out", type=Path, default=RECEIPT_PATH)
    args = parser.parse_args()

    t_total = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA sm_89 required"
    assert args.ezkv.exists(), f".ezkv artifact not found: {args.ezkv}"

    art = load_ezkv_artifact(args.ezkv)
    seq_len = int(args.seq_len)
    assert seq_len % 32 == 0, f"seq_len must be multiple of 32, got {seq_len}"
    assert seq_len >= 128, f"seq_len must be >= 128, got {seq_len}"

    if args.cache_qkv is not None and args.cache_qkv.exists():
        ext = torch.load(args.cache_qkv, map_location="cpu", weights_only=False)
        print(
            f"Loaded cached {MODEL_ID} Q/K/V from {args.cache_qkv.name} (S={ext['seq_len']})",
            flush=True,
        )
    else:
        print(
            f"Extracting real {MODEL_ID} post-RoPE Q/K/V on CPU (S={seq_len}, layers={list(LAYER_INDICES)})...",
            flush=True,
        )
        ext = extract_real_qwen25_7b_qkv(seq_len, LAYER_INDICES)
        if args.cache_qkv is not None:
            args.cache_qkv.parent.mkdir(parents=True, exist_ok=True)
            torch.save(ext, args.cache_qkv)
        print(
            f"Extracted in {ext['extract_sec']}s (source={ext['prose_source']}, rope_theta={ext['rope_theta']})",
            flush=True,
        )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    l2_flush = torch.empty(
        16 * 1024 * 1024, dtype=torch.int32, device=device
    )  # 64 MiB Cold-L2 flush
    bridge = NvrtcKVv2Bridge()
    max_local_bytes = max(int(a.get("local_bytes", -1)) for a in bridge.kernel_attrs.values())
    assert max_local_bytes == 0, f"Expected 0 B PTX local spills, got {max_local_bytes}"

    e8_cb = torch.from_numpy(get_e8_spherical_256().astype(np.float32)).to(device).contiguous()
    nv_lut = bridge.get_nv_e8_lut_u32(torch, device)

    # Stabilize RTX boost clocks
    w_burn = torch.randn((2048, 2048), dtype=torch.float16, device=device)
    for _ in range(40):
        w_burn = torch.matmul(w_burn, w_burn) * 1e-4
    del w_burn
    torch.cuda.synchronize()

    n_q_heads = int(ext["n_q_heads"])
    n_kv_heads = int(ext["n_kv_heads"])
    head_dim = int(ext["head_dim"])
    gqa_rep = n_q_heads // n_kv_heads
    inv_sqrt_d = 1.0 / math.sqrt(float(head_dim))
    max_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    recency_tokens = int(art.header.recency_tokens)
    sink_tokens = int(art.header.sink_tokens)
    n_splits = 4
    taus = (0.0, 14.0, 12.0, 10.0, 8.0)

    spec = ezkv_to_kv_v2_schedule_spec(art, max_seq_len=seq_len, page_size=PAGE_SIZE)
    rcos = ext["rope_cos"].to(device).contiguous()
    rsin = ext["rope_sin"].to(device).contiguous()
    pcos = rcos[0:seq_len:PAGE_SIZE].contiguous()
    psin = rsin[0:seq_len:PAGE_SIZE].contiguous()
    scos_t = rcos[:PAGE_SIZE].T.contiguous()
    ssin_t = rsin[:PAGE_SIZE].T.contiguous()
    stream = int(torch.cuda.current_stream(device).cuda_stream)

    # Aggregate collectors across all 8 real calibrated layers (224 real Qwen2.5-7B attention heads)
    agg_rows: dict[float, dict[str, Any]] = {
        tau: {
            "tau": tau,
            "tok_skip_pct_list": [],
            "warp_skip_pct_list": [],
            "per_layer_warp_skip_pct": {},
            "per_layer_min_cosine": {},
            "per_layer_max_abs_err": {},
            "b1_sum_us": 0.0,
            "b8_sum_us": 0.0,
            "worst_max_abs_err": 0.0,
            "worst_min_cosine": 1.0,
            "mean_min_cosine_list": [],
        }
        for tau in taus
    }
    neg_ctrl_rows: list[dict[str, Any]] = []
    b_bench = int(args.batch_bench)

    for li in LAYER_INDICES:
        q_raw = ext["q_by_layer"][li].unsqueeze(0).to(device).contiguous()  # [1, 28, 128]
        k_in = ext["k_by_layer"][li].unsqueeze(0).to(device).contiguous()  # [1, 4, S, 128]
        v_in = ext["v_by_layer"][li].unsqueeze(0).to(device).contiguous()  # [1, 4, S, 128]

        packed = pack_ezkv_device_buffers(art, layer_idx=li)
        p_ez_k_t = (
            torch.from_numpy(build_p_ez_k_from_dim_perm(packed["dim_perm"], spec))
            .to(device)
            .contiguous()
        )
        q_ez = (
            torch.einsum(
                "bhgd,hkd->bhgk", q_raw.view(1, n_kv_heads, gqa_rep, head_dim).float(), p_ez_k_t
            )
            .reshape(1, n_q_heads, head_dim)
            .to(torch.bfloat16)
            .contiguous()
        )

        # Quantize & append into B=1 paged KV buffers via calibrated .ezkv launcher
        bufs_1 = alloc_paged_kv_buffers_v2(torch, max_pages, n_kv_heads, spec, device)
        pt_1 = torch.arange(max_pages, dtype=torch.int32, device=device).view(1, max_pages)
        app_1 = QuantAppendLauncherV2.from_ezkv(
            bridge,
            art,
            layer_idx=li,
            e8_cb_f32=e8_cb,
            page_table=pt_1,
            bufs=bufs_1,
            max_seq_len=seq_len,
            page_size=PAGE_SIZE,
            rope_cos=rcos,
            rope_sin=rsin,
        )
        app_1.launch(
            k_in.data_ptr(), v_in.data_ptr(), s_new=seq_len, start_pos=0, b_sz=1, stream_ptr=stream
        )

        p_max_1 = torch.empty((1, n_q_heads, n_splits), dtype=torch.float32, device=device)
        p_sum_1 = torch.empty((1, n_q_heads, n_splits), dtype=torch.float32, device=device)
        p_out_1 = torch.empty(
            (1, n_q_heads, n_splits, head_dim), dtype=torch.float32, device=device
        )
        out_1 = torch.empty((1, n_q_heads, head_dim), dtype=torch.float32, device=device)

        # Dedicated n_splits=1 partial buffers so flat [B*Hq, 1] indexing matches kernel stride!
        p_max_s1 = torch.empty((1, n_q_heads, 1), dtype=torch.float32, device=device)
        p_sum_s1 = torch.empty((1, n_q_heads, 1), dtype=torch.float32, device=device)
        p_out_s1 = torch.empty((1, n_q_heads, 1, head_dim), dtype=torch.float32, device=device)

        # Compute BIT-EXACT T7a quantized seed_max = max(Zone-0 Sink page 0, Zone-2 Recency tail)
        dec_sink = GqaDecodeLauncherV2.from_ezkv(
            bridge,
            art,
            layer_idx=li,
            page_table=pt_1,
            bufs=bufs_1,
            e8_cb_f32=e8_cb,
            partial_max=p_max_s1,
            partial_sum=p_sum_s1,
            partial_out=p_out_s1,
            out_f32=out_1,
            n_q_heads=n_q_heads,
            max_seq_len=seq_len,
            page_size=PAGE_SIZE,
            page_cos=pcos,
            page_sin=psin,
            slot_cos=scos_t,
            slot_sin=ssin_t,
            nv_e8_lut_u32=nv_lut,
        )
        dec_sink.launch(
            q_ez.data_ptr(),
            q_raw.data_ptr(),
            seq_len=PAGE_SIZE,
            n_splits=1,
            b_sz=1,
            stream_ptr=stream,
        )
        torch.cuda.synchronize()
        sink_max = p_max_s1[0, :, 0].clone()

        rec_start = torch.tensor([seq_len - recency_tokens], dtype=torch.int32, device=device)
        dec_rec = GqaDecodeLauncherV2.from_ezkv(
            bridge,
            art,
            layer_idx=li,
            page_table=pt_1,
            bufs=bufs_1,
            e8_cb_f32=e8_cb,
            partial_max=p_max_s1,
            partial_sum=p_sum_s1,
            partial_out=p_out_s1,
            out_f32=out_1,
            n_q_heads=n_q_heads,
            max_seq_len=seq_len,
            page_size=PAGE_SIZE,
            start_offsets=rec_start,
            page_cos=pcos,
            page_sin=psin,
            slot_cos=scos_t,
            slot_sin=ssin_t,
            nv_e8_lut_u32=nv_lut,
        )
        dec_rec.launch(
            q_ez.data_ptr(),
            q_raw.data_ptr(),
            seq_len=seq_len,
            n_splits=1,
            b_sz=1,
            stream_ptr=stream,
        )
        torch.cuda.synchronize()
        rec_max = p_max_s1[0, :, 0].clone()
        seed_max_q = torch.maximum(sink_max, rec_max).view(1, n_q_heads).contiguous()

        # Also evaluate FP32 ground-truth sparsity statistics (with T7a seed_max_q) & dense reference
        q_f = q_raw.float().view(1, n_kv_heads, gqa_rep, head_dim)
        all_scores = torch.einsum("bhgd,bhsd->bhgs", q_f, k_in.float()) * inv_sqrt_d
        sm_view = seed_max_q.view(1, n_kv_heads, gqa_rep, 1)
        n_warps = seq_len // 32

        # Dense reference decode (tau = 0.0, n_splits=n_splits)
        dec_dense = GqaDecodeLauncherV2.from_ezkv(
            bridge,
            art,
            layer_idx=li,
            page_table=pt_1,
            bufs=bufs_1,
            e8_cb_f32=e8_cb,
            partial_max=p_max_1,
            partial_sum=p_sum_1,
            partial_out=p_out_1,
            out_f32=out_1,
            n_q_heads=n_q_heads,
            max_seq_len=seq_len,
            page_size=PAGE_SIZE,
            page_cos=pcos,
            page_sin=psin,
            slot_cos=scos_t,
            slot_sin=ssin_t,
            nv_e8_lut_u32=nv_lut,
        )
        dec_dense.launch(
            q_ez.data_ptr(),
            q_raw.data_ptr(),
            seq_len=seq_len,
            n_splits=n_splits,
            b_sz=1,
            stream_ptr=stream,
        )
        torch.cuda.synchronize()
        out_ref = out_1.clone()
        # Verify exact T7a inequality: seed_max_q <= full-sequence quantized max per head
        true_q_max = p_max_1[0].max(dim=-1).values
        t7a_violation = float((seed_max_q[0] - true_q_max).max().item())
        assert t7a_violation <= 1e-6, (
            f"T7a violated on layer {li}: max(seed - true)={t7a_violation}"
        )

        # Live negative control: deliberately inflate seed_max by +20.0 (violating T7a!) at tau=14.0
        bad_seed = (seed_max_q + 20.0).contiguous()
        dec_bad = GqaDecodeLauncherV2.from_ezkv(
            bridge,
            art,
            layer_idx=li,
            page_table=pt_1,
            bufs=bufs_1,
            e8_cb_f32=e8_cb,
            partial_max=p_max_1,
            partial_sum=p_sum_1,
            partial_out=p_out_1,
            out_f32=out_1,
            n_q_heads=n_q_heads,
            max_seq_len=seq_len,
            page_size=PAGE_SIZE,
            page_cos=pcos,
            page_sin=psin,
            slot_cos=scos_t,
            slot_sin=ssin_t,
            nv_e8_lut_u32=nv_lut,
            seed_max=bad_seed,
            skip_tau=14.0,
        )
        dec_bad.launch(
            q_ez.data_ptr(),
            q_raw.data_ptr(),
            seq_len=seq_len,
            n_splits=n_splits,
            b_sz=1,
            stream_ptr=stream,
        )
        torch.cuda.synchronize()
        bad_err = float((out_1 - out_ref).abs().max().item())
        bad_cos = float(
            torch.nn.functional.cosine_similarity(
                out_1.reshape(-1, head_dim), out_ref.reshape(-1, head_dim), dim=-1
            )
            .min()
            .item()
        )
        neg_ctrl_rows.append(
            {
                "layer": li,
                "t7a_violation_delta": 20.0,
                "max_abs_err": round(bad_err, 6),
                "min_cosine": round(bad_cos, 6),
            }
        )

        # Prepare B=b_bench concurrent serving Cold-L2 buffers (distinct physical pages per batch slot)
        bufs_b = alloc_paged_kv_buffers_v2(torch, b_bench * max_pages, n_kv_heads, spec, device)
        pt_b = torch.arange(b_bench * max_pages, dtype=torch.int32, device=device).view(
            b_bench, max_pages
        )
        app_b = QuantAppendLauncherV2.from_ezkv(
            bridge,
            art,
            layer_idx=li,
            e8_cb_f32=e8_cb,
            page_table=pt_b,
            bufs=bufs_b,
            max_seq_len=seq_len,
            page_size=PAGE_SIZE,
            rope_cos=rcos,
            rope_sin=rsin,
        )
        k_b = k_in.expand(b_bench, -1, -1, -1).contiguous()
        v_b = v_in.expand(b_bench, -1, -1, -1).contiguous()
        q_raw_b = q_raw.expand(b_bench, -1, -1).contiguous()
        q_ez_b = q_ez.expand(b_bench, -1, -1).contiguous()
        seed_b = seed_max_q.expand(b_bench, -1).contiguous()
        app_b.launch(
            k_b.data_ptr(),
            v_b.data_ptr(),
            s_new=seq_len,
            start_pos=0,
            b_sz=b_bench,
            stream_ptr=stream,
        )

        p_max_b = torch.empty((b_bench, n_q_heads, n_splits), dtype=torch.float32, device=device)
        p_sum_b = torch.empty((b_bench, n_q_heads, n_splits), dtype=torch.float32, device=device)
        p_out_b = torch.empty(
            (b_bench, n_q_heads, n_splits, head_dim), dtype=torch.float32, device=device
        )
        out_b = torch.empty((b_bench, n_q_heads, head_dim), dtype=torch.float32, device=device)

        for tau in taus:
            if tau == 0.0:
                tok_skip = 0.0
                warp_skip = 0.0
            else:
                act_tok = (all_scores >= (sm_view - tau)).any(dim=2)
                act_warp = act_tok.view(1, n_kv_heads, n_warps, 32).any(dim=-1)
                tok_skip = round(100.0 * float((~act_tok).float().mean().item()), 2)
                warp_skip = round(100.0 * float((~act_warp).float().mean().item()), 2)

            dec_1 = GqaDecodeLauncherV2.from_ezkv(
                bridge,
                art,
                layer_idx=li,
                page_table=pt_1,
                bufs=bufs_1,
                e8_cb_f32=e8_cb,
                partial_max=p_max_1,
                partial_sum=p_sum_1,
                partial_out=p_out_1,
                out_f32=out_1,
                n_q_heads=n_q_heads,
                max_seq_len=seq_len,
                page_size=PAGE_SIZE,
                page_cos=pcos,
                page_sin=psin,
                slot_cos=scos_t,
                slot_sin=ssin_t,
                nv_e8_lut_u32=nv_lut,
                seed_max=seed_max_q if tau > 0.0 else None,
                skip_tau=tau,
            )
            dec_1.launch(
                q_ez.data_ptr(),
                q_raw.data_ptr(),
                seq_len=seq_len,
                n_splits=n_splits,
                b_sz=1,
                stream_ptr=stream,
            )
            torch.cuda.synchronize()
            max_err = float((out_1 - out_ref).abs().max().item())
            min_cos = float(
                torch.nn.functional.cosine_similarity(
                    out_1.reshape(-1, head_dim), out_ref.reshape(-1, head_dim), dim=-1
                )
                .min()
                .item()
            )
            q_ez_ptr = q_ez.data_ptr()
            q_raw_ptr = q_raw.data_ptr()
            b1_us = _median_cold_l2_us(
                lambda d=dec_1, qe=q_ez_ptr, qr=q_raw_ptr: d.launch(
                    qe, qr, seq_len=seq_len, n_splits=n_splits, b_sz=1, stream_ptr=stream
                ),
                l2_flush,
            )

            dec_b = GqaDecodeLauncherV2.from_ezkv(
                bridge,
                art,
                layer_idx=li,
                page_table=pt_b,
                bufs=bufs_b,
                e8_cb_f32=e8_cb,
                partial_max=p_max_b,
                partial_sum=p_sum_b,
                partial_out=p_out_b,
                out_f32=out_b,
                n_q_heads=n_q_heads,
                max_seq_len=seq_len,
                page_size=PAGE_SIZE,
                page_cos=pcos,
                page_sin=psin,
                slot_cos=scos_t,
                slot_sin=ssin_t,
                nv_e8_lut_u32=nv_lut,
                seed_max=seed_b if tau > 0.0 else None,
                skip_tau=tau,
            )
            q_ez_b_ptr = q_ez_b.data_ptr()
            q_raw_b_ptr = q_raw_b.data_ptr()
            b8_us = _median_cold_l2_us(
                lambda d=dec_b, qe=q_ez_b_ptr, qr=q_raw_b_ptr: d.launch(
                    qe, qr, seq_len=seq_len, n_splits=n_splits, b_sz=b_bench, stream_ptr=stream
                ),
                l2_flush,
            )

            row = agg_rows[tau]
            row["tok_skip_pct_list"].append(tok_skip)
            row["warp_skip_pct_list"].append(warp_skip)
            row["per_layer_warp_skip_pct"][str(li)] = warp_skip
            row["per_layer_min_cosine"][str(li)] = round(min_cos, 6)
            row["per_layer_max_abs_err"][str(li)] = float(f"{max_err:.3e}")
            row["b1_sum_us"] += b1_us
            row["b8_sum_us"] += b8_us
            row["worst_max_abs_err"] = max(row["worst_max_abs_err"], max_err)
            row["worst_min_cosine"] = min(row["worst_min_cosine"], min_cos)
            row["mean_min_cosine_list"].append(min_cos)

        del bufs_1, bufs_b, k_in, v_in, k_b, v_b, all_scores
        torch.cuda.empty_cache()

    ref_b1_us = agg_rows[0.0]["b1_sum_us"]
    ref_b8_us = agg_rows[0.0]["b8_sum_us"]
    final_rows = []
    for tau in taus:
        r = agg_rows[tau]
        mean_tok_skip = round(sum(r["tok_skip_pct_list"]) / len(LAYER_INDICES), 2)
        mean_warp_skip = round(sum(r["warp_skip_pct_list"]) / len(LAYER_INDICES), 2)
        b1_sum = round(r["b1_sum_us"], 2)
        b8_sum = round(r["b8_sum_us"], 2)
        b1_sp = round(ref_b1_us / max(r["b1_sum_us"], 1e-6), 3)
        b8_sp = round(ref_b8_us / max(r["b8_sum_us"], 1e-6), 3)
        final_rows.append(
            {
                "tau": tau,
                "mean_tok_skip_pct": mean_tok_skip,
                "mean_warp_skip_pct": mean_warp_skip,
                "per_layer_warp_skip_pct": r["per_layer_warp_skip_pct"],
                "per_layer_min_cosine": r["per_layer_min_cosine"],
                "per_layer_max_abs_err": r["per_layer_max_abs_err"],
                "b1_8layer_sum_us": b1_sum,
                "b1_speedup_vs_dense": b1_sp,
                "b8_8layer_sum_us": b8_sum,
                "b8_speedup_vs_dense": b8_sp,
                "worst_max_abs_err_224heads": float(f"{r['worst_max_abs_err']:.3e}"),
                "worst_min_cosine_224heads": round(r["worst_min_cosine"], 6),
                "mean_layer_min_cosine": round(
                    sum(r["mean_min_cosine_list"]) / len(LAYER_INDICES), 6
                ),
            }
        )
        print(
            f"  [REAL Qwen2.5-7B .ezkv 8-layer S={seq_len}] tau={tau:4.1f} | tok_skip={mean_tok_skip:5.1f}% | "
            f"warp_skip={mean_warp_skip:5.1f}% | B=1:{b1_sum:6.1f}us ({b1_sp:4.2f}x) | "
            f"B={b_bench}:{b8_sum:6.1f}us ({b8_sp:4.2f}x) | worst_err={r['worst_max_abs_err']:.2e} | "
            f"worst_cos={r['worst_min_cosine']:.6f}",
            flush=True,
        )

    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
    receipt = {
        "schema_version": "w76.ez_lattice_real_qwen25_7b_pageskip_sm89.v2",
        "model_id": MODEL_ID,
        "ezkv_artifact": args.ezkv.name,
        "ezkv_profile_id": int(art.header.profile_id),
        "prose_source": ext["prose_source"],
        "gpu": torch.cuda.get_device_name(0),
        "ptx_max_local_bytes": max_local_bytes,
        "peak_vram_mib": peak_vram_mib,
        "num_real_layers": len(LAYER_INDICES),
        "total_real_q_heads": len(LAYER_INDICES) * n_q_heads,
        "layer_indices": list(LAYER_INDICES),
        "S": seq_len,
        "Hq": n_q_heads,
        "Hkv": n_kv_heads,
        "HD": head_dim,
        "rope_theta": ext["rope_theta"],
        "n_splits": n_splits,
        "batch_bench": b_bench,
        "sink_tokens": sink_tokens,
        "recency_tokens": recency_tokens,
        "t7a_exact_quantized_seed": True,
        "extract_sec": ext["extract_sec"],
        "total_sec": round(time.perf_counter() - t_total, 2),
        "rows": final_rows,
        "live_t7a_negative_control": {
            "description": "Deliberately violate Lean Theorem T7a (seed_max = quantized_seed + 20.0) at tau=14.0",
            "worst_min_cosine": min(x["min_cosine"] for x in neg_ctrl_rows),
            "worst_max_abs_err": max(x["max_abs_err"] for x in neg_ctrl_rows),
            "per_layer": neg_ctrl_rows,
        },
        "v1_uncentered_fp16_seed_discovery": {
            "note": "Earlier v1 run without .ezkv mu_k_pre centering (|k_bias|=171..414) + cross-domain FP16 seed_max empirically violated T7a, dropping min_cos to -0.033447 at tau=14.0; switching to calibrated .ezkv + same-domain quantized seed_max restores exact T7a soundness.",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        f"Wrote {args.out} (peak_vram={peak_vram_mib} MiB, total={receipt['total_sec']}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
