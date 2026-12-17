"""EZ-Lattice v2.0 Cross-Architecture Mean-Centered (R_m*mu_k) Baseline Ablation.

Provides an apples-to-apples sink=0 comparison where ALL three methods receive the exact
same closed-form pre-RoPE mean separation (R_m * mu_k_pre) calibrated on mechanically
decontaminated WikiText-2 text (0 holdout overlaps):
  1. TurboQuant_k2v2 + R_m*mu_k  (68.0 B/tok/head D=128; 36.0 B D=64; Haar + 2b Lloyd-Max)
  2. E8_KV_k2v2      + R_m*mu_k  (66.0 B/tok/head D=128; 34.0 B D=64; FWHT + native sm_89 bijective NV-E8 + UE5M3)
  3. EZ_v2_native_sm89           (64.0 B/tok/head D=128 = 8.000x; 34.0 B D=64 = 7.529x; whole-pair QK RoPE + native sm_89)

Evaluates identical prompts & token sequences on:
  - Qwen/Qwen2.5-7B-Instruct (D=128): WT2 sink=0 PPL (512/2K/4K/8K + Val-2K), ARC-Challenge (n=200), GSM8K (n=128)
  - HuggingFaceTB/SmolLM2-1.7B (D=64): WT2 sink=0 PPL (512/2K/4K/8K + Val-2K), ARC-Challenge (n=200)

Computes exact two-sided paired McNemar p-values and 5,000-draw paired bootstrap 95% CIs,
enforces GPU quiescence + Ollama size_vram == 0 + strict <= 12.0 GiB VRAM cap, and writes
`results/v2_centered_baseline_ablation.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.cuda_sm89_parity_and_bench import check_gpu_quiescence  # noqa: E402
from bench.suite_b_kv_qwen7b import (  # noqa: E402
    _left_pad_batch,
    _normalize_num_str,
    build_decontaminated_calibration_texts,
    calibrate_kv_bases,
    paired_bootstrap_ci,
    quantize_lloyd_max_torch,
)
from bench.v2_phase0_value_shootout import load_wikitext2_tokens  # noqa: E402
from bench.v2_phase05_rope_pair_gate import (  # noqa: E402
    calibrate_rope_pair_stats,
)
from bench.v2_suite_b_native_sm89 import (  # noqa: E402
    NativeSM89PagedKVCacheV2,
    _build_pair_p_ez_k_layers,
    build_rope_kernel_tables,
    mcnemar_exact_p,
)
from src.ez_lattice.kv_v2 import (  # noqa: E402
    DEFAULT_NV_E8_BETA,
    quantize_band_nv_e8_np,
)
from src.ez_lattice.lattices import get_e8_spherical_256  # noqa: E402
from src.ez_lattice.nvrtc_kv_v2 import KVv2ScheduleSpec, NvrtcKVv2Bridge  # noqa: E402
from src.ez_lattice.planner import orthogonal_band_equalizer  # noqa: E402


def roundtrip_ue5m3_torch(s: torch.Tensor) -> torch.Tensor:
    """Bit-exact PyTorch GPU roundtrip of unsigned UE5M3 scale (identical to encode/decode_ue5m3_scale_np)."""
    x = torch.clamp(s.float(), min=0.0).contiguous()
    bits = x.view(torch.int32)
    exp_f32 = ((bits >> 23) & 0xFF) - 127
    mant_f32 = bits & 0x7FFFFF
    mant_round = (mant_f32 + 0x80000) >> 20
    carry = mant_round >= 8
    exp_adj = exp_f32 + carry.to(torch.int32)
    mant_adj = torch.where(carry, torch.zeros_like(mant_round), mant_round)
    e_code = exp_adj + 19

    under = (x <= 0.0) | (e_code <= 0)
    over = e_code >= 31
    code = torch.where(
        under,
        torch.zeros_like(e_code),
        torch.where(over, torch.full_like(e_code, 0xFF), (e_code << 3) | mant_adj),
    )
    e = (code >> 3) & 0x1F
    m = code & 0x7
    f_bits = torch.where(code == 0, torch.zeros_like(code), ((e + 108) << 23) | (m << 20))
    return f_bits.view(torch.float32)


def quantize_nve8_ue5m3_gpu(x_f32: torch.Tensor, bridge: NvrtcKVv2Bridge) -> torch.Tensor:
    """Exact native sm_89 bijective NV-E8 + 1-byte UE5M3 quantization on GPU (matches EZ-v2.0 codec bit-for-bit)."""
    orig_shape = x_f32.shape
    rms = torch.sqrt(torch.mean(x_f32 * x_f32, dim=-1, keepdim=True)).clamp_min(1e-6)
    xn_blk = (x_f32 / rms).reshape(-1, 8).contiguous()
    n_blk = int(xn_blk.shape[0])
    out_codes = torch.empty((n_blk,), dtype=torch.uint16, device=x_f32.device)
    out_pts = torch.empty((n_blk, 8), dtype=torch.float32, device=x_f32.device)
    stream = int(torch.cuda.current_stream(x_f32.device).cuda_stream)
    bridge.launch_nv_e8_roundtrip(
        xn_blk, out_codes, out_pts, beta=DEFAULT_NV_E8_BETA, stream_ptr=stream
    )
    pts = out_pts.reshape(orig_shape)
    num = torch.sum(x_f32 * pts, dim=-1, keepdim=True)
    den = torch.sum(pts * pts, dim=-1, keepdim=True).clamp_min(1e-8)
    raw_a = torch.clamp(num / den, min=0.0)
    scales = roundtrip_ue5m3_torch(raw_a)
    return pts * scales


def verify_nve8_ue5m3_gpu_parity(bridge: NvrtcKVv2Bridge, dev: torch.device) -> dict[str, float]:
    """Verify GPU bijective NV-E8 + UE5M3 helper matches CPU reference to <= 1e-5 on D=128 & D=64."""
    rng = np.random.default_rng(20261217)
    out: dict[str, float] = {}
    for d in (128, 64):
        x_np = rng.standard_normal((256, d)).astype(np.float32) * rng.uniform(
            0.05, 8.0, size=(256, 1)
        ).astype(np.float32)
        _, _, ref_np = quantize_band_nv_e8_np(x_np, beta=DEFAULT_NV_E8_BETA, scale_mode="ue5m3")
        got_t = quantize_nve8_ue5m3_gpu(torch.from_numpy(x_np).to(dev), bridge)
        torch.cuda.synchronize()
        err = float(np.max(np.abs(got_t.cpu().numpy() - ref_np)))
        if err > 1e-5:
            raise RuntimeError(f"GPU NV-E8+UE5M3 parity failed on D={d}: max_abs_err={err}")
        out[f"d{d}_max_abs_err"] = round(err, 9)
    return out


def _apply_rope_to_mu(
    mu_l: torch.Tensor,
    pos_ids: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
) -> torch.Tensor:
    """Compute exact R_m * mu_k_pre of shape (B, Hkv, S, D) for pos_ids (B, S)."""
    half = int(mu_l.shape[-1]) // 2
    idx = pos_ids.to(device=rope_cos.device, dtype=torch.long)
    c = rope_cos[idx][:, None, :, :]  # (B, 1, S, half)
    s = rope_sin[idx][:, None, :, :]  # (B, 1, S, half)
    mu_a = mu_l[None, :, None, :half]  # (1, Hkv, 1, half)
    mu_b = mu_l[None, :, None, half:]
    return torch.cat([mu_a * c - mu_b * s, mu_b * c + mu_a * s], dim=-1)


class _MeanCenteredBaselineCache(DynamicCache):
    """Exact R_m*mu_k-centered KV cache for TurboQuant_k2v2+R_m*mu_k or E8_KV_k2v2+R_m*mu_k."""

    def __init__(
        self,
        method: str,
        mu_k_pre_layers: list[torch.Tensor],
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        h_rot: torch.Tensor,
        bridge: NvrtcKVv2Bridge,
        dev: torch.device,
    ) -> None:
        super().__init__()
        self.method = method
        self.mu_k_pre_layers = mu_k_pre_layers
        self.rope_cos = rope_cos
        self.rope_sin = rope_sin
        self.h_rot = h_rot
        self.bridge = bridge
        self.dev = dev
        self.cur_pos_ids: torch.Tensor | None = None

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args: Any,
        **kw: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_dev = key_states.device
        dt = key_states.dtype
        assert self.cur_pos_ids is not None, "cur_pos_ids must be set before forward()"
        k_f = key_states.to(self.dev).float()
        v_f = value_states.to(self.dev).float()
        r_mu = _apply_rope_to_mu(
            self.mu_k_pre_layers[layer_idx], self.cur_pos_ids, self.rope_cos, self.rope_sin
        )
        k_res = k_f - r_mu

        h = self.h_rot
        if self.method == "TurboQuant_k2v2_centered":
            k_res_hat = quantize_lloyd_max_torch(k_res @ h.T, bits=2) @ h
            v_hat = quantize_lloyd_max_torch(v_f @ h.T, bits=2) @ h
        elif self.method == "E8_KV_k2v2_centered":
            k_res_hat = quantize_nve8_ue5m3_gpu(k_res @ h.T, self.bridge) @ h
            v_hat = quantize_nve8_ue5m3_gpu(v_f @ h.T, self.bridge) @ h
        else:
            raise ValueError(f"Unknown centered baseline method: {self.method}")

        k_hat = (k_res_hat + r_mu).to(device=orig_dev, dtype=dt)
        v_out = v_hat.to(device=orig_dev, dtype=dt)
        return super().update(k_hat, v_out, layer_idx, *args, **kw)


def _paired_summary(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    return {
        "diff_pp": round(float((a.mean() - b.mean()) * 100.0), 2),
        "mcnemar_p": round(mcnemar_exact_p(a, b), 6),
        "bootstrap_95ci": paired_bootstrap_ci(
            a.astype(np.float64), b.astype(np.float64), n_boot=5000
        ),
        "n_a_only": int(np.sum((a == 1) & (b == 0))),
        "n_b_only": int(np.sum((a == 0) & (b == 1))),
    }


def run_model_centered_ablation(
    model_name: str,
    bridge: NvrtcKVv2Bridge,
    e8_cb_t: torch.Tensor,
    dev: torch.device,
    gsm8k_n: int,
    arc_n: int,
    max_gpu_mib: str,
) -> dict[str, Any]:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    print(f"\n=== Centered Baseline Ablation (sink=0): {model_name} ===", flush=True)
    tok: Any = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model: Any = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="auto" if "7B" in model_name else "cuda:0",
        max_memory={0: max_gpu_mib, "cpu": "48GiB"} if "7B" in model_name else None,
        attn_implementation="sdpa",
        local_files_only=True,
        use_kernels=False,
    )
    model.eval()
    emb_dev = next(model.model.embed_tokens.parameters()).device
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    n_l = int(model.config.num_hidden_layers)
    n_q = int(model.config.num_attention_heads)
    n_kv = int(model.config.num_key_value_heads)
    hd = int(getattr(model.config, "head_dim", model.config.hidden_size // n_q))

    cos_full, sin_full, rcos, rsin, pcos, psin, scos_t, ssin_t = build_rope_kernel_tables(
        model, 10240, dev
    )

    wt_ids, holdout_texts = load_wikitext2_tokens(tok, max_tokens=16384)
    ds_val = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="validation",
        download_mode="reuse_cache_if_exists",
    )
    val_text = "\n".join(str(x) for x in ds_val["text"] if len(str(x).strip()) > 0)
    val_ids = tok(val_text, return_tensors="pt", add_special_tokens=False).input_ids[:, :4096]
    cal_seqs, decontam = build_decontaminated_calibration_texts(
        tok, [*holdout_texts, val_text[:100_000]], n_seqs=48, seq_len=512
    )
    dec_ov = int(decontam["holdout_overlaps"]) if isinstance(decontam, dict) else int(decontam)
    if dec_ov != 0:
        raise RuntimeError(f"Decontamination failed on {model_name}: {dec_ov}")

    pair_stats = calibrate_rope_pair_stats(model, cal_seqs, cos_full[:512], sin_full[:512], dev)
    mu_k_layers: list[torch.Tensor] = [t.to(dev).contiguous() for t in pair_stats["mu_k_pre"]]
    spec_primary = (
        KVv2ScheduleSpec(128, 16, 4, 6, 8, 0, scale_mode=1, codec_mode=0, v_apply_fwht=True)
        if hd == 128
        else KVv2ScheduleSpec(64, 8, 4, 3, 4, 0, scale_mode=1, codec_mode=0, v_apply_fwht=True)
    )
    p_ez_k_primary = _build_pair_p_ez_k_layers(pair_stats["perm_qk"], spec_primary, dev)
    v1_basis = calibrate_kv_bases(model, cal_seqs, max_cal_seqs=8, cal_len=256)
    h_iso_gpu = v1_basis.h_iso.to(dev).float().contiguous()
    h_fwht_gpu = (
        torch.from_numpy(orthogonal_band_equalizer(hd).astype(np.float32)).to(dev).contiguous()
    )

    # Exact byte budgets per token per KV head
    bytes_map = {
        "TurboQuant_k2v2_centered": {
            "k_bytes": hd / 4.0 + 2.0,
            "v_bytes": hd / 4.0 + 2.0,
            "total_bytes_per_tok_head": hd / 2.0 + 4.0,
            "compression_vs_fp16": round((hd * 4.0) / (hd / 2.0 + 4.0), 3),
        },
        "E8_KV_k2v2_centered": {
            "k_bytes": hd / 4.0 + 1.0,
            "v_bytes": hd / 4.0 + 1.0,
            "total_bytes_per_tok_head": hd / 2.0 + 2.0,
            "compression_vs_fp16": round((hd * 4.0) / (hd / 2.0 + 2.0), 3),
        },
        "EZ_v2_native_sm89": spec_primary.exact_bytes(),
    }

    # ---- Helper: WT2 sink=0 PPL for Centered Baselines ----
    def eval_centered_wt2(
        method: str, ctx_lens: list[int], token_source: torch.Tensor | None = None
    ) -> dict[str, float]:
        src = wt_ids if token_source is None else token_source
        h_rot = h_iso_gpu if method == "TurboQuant_k2v2_centered" else h_fwht_gpu
        res_ppl: dict[str, float] = {}
        for cl in ctx_lens:
            ids = src[:, :cl]
            cache = _MeanCenteredBaselineCache(method, mu_k_layers, rcos, rsin, h_rot, bridge, dev)
            nll = 0.0
            ntok = 0
            chunk_sz = 256
            with torch.no_grad():
                for pos in range(0, cl - 1, chunk_sz):
                    end = min(pos + chunk_sz, cl - 1)
                    inp = ids[:, pos:end].to(emb_dev)
                    tgt = ids[:, pos + 1 : end + 1].to(emb_dev)
                    pos_ids = torch.arange(pos, end, device=emb_dev).unsqueeze(0)
                    cache.cur_pos_ids = pos_ids
                    out = model(
                        input_ids=inp, position_ids=pos_ids, past_key_values=cache, use_cache=True
                    )
                    logits = out.logits.float()
                    nll += float(
                        torch.nn.functional.cross_entropy(
                            logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum"
                        ).item()
                    )
                    ntok += int(tgt.numel())
                    del out, logits
            res_ppl[f"ctx_{cl}"] = round(float(np.exp(nll / max(ntok, 1))), 4)
            del cache
            gc.collect()
            torch.cuda.empty_cache()
        return res_ppl

    # ---- Helper: WT2 sink=0 PPL for EZ-v2.0 native sm_89 ----
    def eval_ez_wt2(
        ctx_lens: list[int], token_source: torch.Tensor | None = None
    ) -> dict[str, float]:
        prev_impl = model.config._attn_implementation
        src = wt_ids if token_source is None else token_source
        res_ppl: dict[str, float] = {}
        try:
            for cl in ctx_lens:
                ids = src[:, :cl]
                ez_cache = NativeSM89PagedKVCacheV2(
                    bridge,
                    spec_primary,
                    n_l,
                    n_kv,
                    1,
                    cl + 32,
                    p_ez_k_primary,
                    mu_k_layers,
                    None,
                    rcos,
                    rsin,
                    pcos,
                    psin,
                    scos_t,
                    ssin_t,
                    e8_cb_t,
                    dev,
                    sink_keep=0,
                )

                def _make_p_attn(cache_ref: NativeSM89PagedKVCacheV2) -> Any:
                    def _p_attn(
                        module: Any,
                        query: torch.Tensor,
                        key_t: torch.Tensor,
                        value_t: torch.Tensor,
                        attention_mask: Any,
                        scaling: float,
                        **kwargs: Any,
                    ) -> tuple[torch.Tensor, None]:
                        li = int(module.layer_idx)
                        s_tot = cache_ref.append_native_sm89(key_t, value_t, li)
                        l_q = int(query.shape[2])
                        if l_q == 1:
                            return cache_ref.decode_native_sm89(
                                query, li, scaling, return_bshd=True
                            ), None
                        k_dq, v_dq = cache_ref.dequantize_prefix_for_prefill(li, s_tot)
                        q_gpu = query.to(device=cache_ref.device, dtype=k_dq.dtype)
                        q_idx = torch.arange(s_tot - l_q, s_tot, device=cache_ref.device)[:, None]
                        k_idx = torch.arange(s_tot, device=cache_ref.device)[None, :]
                        out_h = torch.nn.functional.scaled_dot_product_attention(
                            q_gpu,
                            k_dq,
                            v_dq,
                            attn_mask=(k_idx <= q_idx),
                            scale=scaling,
                            enable_gqa=(n_q != n_kv),
                        ).to(device=query.device, dtype=query.dtype)
                        return out_h.transpose(1, 2).contiguous(), None

                    return _p_attn

                ALL_ATTENTION_FUNCTIONS["ez_v2_native"] = _make_p_attn(ez_cache)
                model.config._attn_implementation = "ez_v2_native"
                nll = 0.0
                ntok = 0
                try:
                    with torch.no_grad():
                        for pos in range(0, cl - 1, 256):
                            end = min(pos + 256, cl - 1)
                            inp = ids[:, pos:end].to(emb_dev)
                            tgt = ids[:, pos + 1 : end + 1].to(emb_dev)
                            pos_ids = torch.arange(pos, end, device=emb_dev).unsqueeze(0)
                            out = model(input_ids=inp, position_ids=pos_ids, use_cache=False)
                            logits = out.logits.float()
                            nll += float(
                                torch.nn.functional.cross_entropy(
                                    logits.reshape(-1, logits.shape[-1]),
                                    tgt.reshape(-1),
                                    reduction="sum",
                                ).item()
                            )
                            ntok += int(tgt.numel())
                            del out, logits
                    res_ppl[f"ctx_{cl}"] = round(float(np.exp(nll / max(ntok, 1))), 4)
                finally:
                    ALL_ATTENTION_FUNCTIONS.pop("ez_v2_native", None)
                    del ez_cache
                    gc.collect()
                    torch.cuda.empty_cache()
        finally:
            model.config._attn_implementation = prev_impl
            ALL_ATTENTION_FUNCTIONS.pop("ez_v2_native", None)
        return res_ppl

    # ---- Helper: Batched Greedy Generation for Centered Baselines ----
    def generate_centered(
        prompts: list[str], method: str, max_new_tokens: int, batch_size: int, tag: str
    ) -> list[str]:
        h_rot = h_iso_gpu if method == "TurboQuant_k2v2_centered" else h_fwht_gpu
        outputs: list[str] = []
        n_batches = (len(prompts) + batch_size - 1) // batch_size
        t_m0 = time.time()
        for bi_idx, b0 in enumerate(range(0, len(prompts), batch_size)):
            sub = prompts[b0 : b0 + batch_size]
            seqs = [tok.encode(p, add_special_tokens=True) for p in sub]
            in_ids, attn_mask, pos_ids = _left_pad_batch(seqs, int(tok.pad_token_id), emb_dev)
            cache = _MeanCenteredBaselineCache(method, mu_k_layers, rcos, rsin, h_rot, bridge, dev)
            with torch.no_grad():
                cache.cur_pos_ids = pos_ids
                out = model(
                    input_ids=in_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                gen_ids = [next_tok]
                cur_pos = pos_ids[:, -1:] + 1
                cur_mask = torch.cat(
                    [
                        attn_mask,
                        torch.ones((in_ids.shape[0], 1), dtype=attn_mask.dtype, device=emb_dev),
                    ],
                    dim=1,
                )
                finished = next_tok.squeeze(-1) == tok.eos_token_id
                for _ in range(max_new_tokens - 1):
                    if bool(finished.all().item()):
                        break
                    cache.cur_pos_ids = cur_pos
                    out = model(
                        input_ids=next_tok,
                        attention_mask=cur_mask,
                        position_ids=cur_pos,
                        past_key_values=cache,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                    gen_ids.append(next_tok)
                    cur_pos = cur_pos + 1
                    cur_mask = torch.cat(
                        [
                            cur_mask,
                            torch.ones((in_ids.shape[0], 1), dtype=attn_mask.dtype, device=emb_dev),
                        ],
                        dim=1,
                    )
                    finished = finished | (next_tok.squeeze(-1) == tok.eos_token_id)
            cat_ids = torch.cat(gen_ids, dim=1).cpu().tolist()
            outputs.extend(
                str(tok.decode(row_ids, skip_special_tokens=True)) for row_ids in cat_ids
            )
            del cache
            gc.collect()
            torch.cuda.empty_cache()
            print(
                f"    [{tag}] {method:25s} batch {bi_idx + 1}/{n_batches} done ({time.time() - t_m0:.1f}s)",
                flush=True,
            )
        return outputs

    # ---- Helper: Batched Greedy Generation for EZ-v2.0 native sm_89 ----
    def generate_ez_native(
        prompts: list[str], max_new_tokens: int, batch_size: int, tag: str
    ) -> list[str]:
        prev_impl = model.config._attn_implementation
        outputs: list[str] = []
        n_batches = (len(prompts) + batch_size - 1) // batch_size
        t_m0 = time.time()
        try:
            for bi_idx, b0 in enumerate(range(0, len(prompts), batch_size)):
                sub = prompts[b0 : b0 + batch_size]
                seqs = [tok.encode(p, add_special_tokens=True) for p in sub]
                in_ids, attn_mask, pos_ids = _left_pad_batch(seqs, int(tok.pad_token_id), emb_dev)
                bsz, s_p = in_ids.shape
                pad_lens = [int((attn_mask[bi] == 0).sum().item()) for bi in range(bsz)]
                ez_cache = NativeSM89PagedKVCacheV2(
                    bridge,
                    spec_primary,
                    n_l,
                    n_kv,
                    bsz,
                    s_p + max_new_tokens + 16,
                    p_ez_k_primary,
                    mu_k_layers,
                    None,
                    rcos,
                    rsin,
                    pcos,
                    psin,
                    scos_t,
                    ssin_t,
                    e8_cb_t,
                    dev,
                    sink_keep=0,
                    pad_lens=pad_lens,
                    fast_bf16_q_proj=False,
                )

                def _make_g_attn(cache_ref: NativeSM89PagedKVCacheV2, p_lens: list[int]) -> Any:
                    def _g_attn(
                        module: Any,
                        query: torch.Tensor,
                        key_t: torch.Tensor,
                        value_t: torch.Tensor,
                        attention_mask: Any,
                        scaling: float,
                        **kwargs: Any,
                    ) -> tuple[torch.Tensor, None]:
                        li = int(module.layer_idx)
                        s_tot = cache_ref.append_native_sm89(key_t, value_t, li)
                        l_q = int(query.shape[2])
                        if l_q == 1:
                            return cache_ref.decode_native_sm89(
                                query, li, scaling, return_bshd=True
                            ), None
                        k_dq, v_dq = cache_ref.dequantize_prefix_for_prefill(li, s_tot)
                        q_gpu = query.to(device=cache_ref.device, dtype=k_dq.dtype)
                        q_idx = torch.arange(s_tot - l_q, s_tot, device=cache_ref.device)[
                            None, None, :, None
                        ]
                        k_idx = torch.arange(s_tot, device=cache_ref.device)[None, None, None, :]
                        c_mask = k_idx <= q_idx
                        if any(p_lens):
                            so_b = torch.tensor(p_lens, device=cache_ref.device)[
                                :, None, None, None
                            ]
                            c_mask = (c_mask & (k_idx >= so_b)) | (k_idx == q_idx)
                        out_h = torch.nn.functional.scaled_dot_product_attention(
                            q_gpu,
                            k_dq,
                            v_dq,
                            attn_mask=c_mask,
                            scale=scaling,
                            enable_gqa=(n_q != n_kv),
                        ).to(device=query.device, dtype=query.dtype)
                        return out_h.transpose(1, 2).contiguous(), None

                    return _g_attn

                ALL_ATTENTION_FUNCTIONS["ez_v2_native"] = _make_g_attn(ez_cache, pad_lens)
                model.config._attn_implementation = "ez_v2_native"
                try:
                    with torch.no_grad():
                        last_logits: torch.Tensor | None = None
                        for c0 in range(0, s_p, 512):
                            c1 = min(s_p, c0 + 512)
                            out = model(
                                input_ids=in_ids[:, c0:c1],
                                position_ids=pos_ids[:, c0:c1],
                                use_cache=False,
                                logits_to_keep=1 if c1 == s_p else 0,
                            )
                            last_logits = out.logits[:, -1, :]
                            del out
                        assert last_logits is not None
                        next_tok = torch.argmax(last_logits, dim=-1, keepdim=True)
                        gen_ids = [next_tok]
                        cur_pos = pos_ids[:, -1:] + 1
                        finished = next_tok.squeeze(-1) == tok.eos_token_id
                        for _ in range(max_new_tokens - 1):
                            if bool(finished.all().item()):
                                break
                            out = model(
                                input_ids=next_tok,
                                position_ids=cur_pos,
                                use_cache=False,
                                logits_to_keep=1,
                            )
                            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                            gen_ids.append(next_tok)
                            cur_pos = cur_pos + 1
                            finished = finished | (next_tok.squeeze(-1) == tok.eos_token_id)
                    cat_ids = torch.cat(gen_ids, dim=1).cpu().tolist()
                    outputs.extend(
                        str(tok.decode(row_ids, skip_special_tokens=True)) for row_ids in cat_ids
                    )
                finally:
                    ALL_ATTENTION_FUNCTIONS.pop("ez_v2_native", None)
                    del ez_cache
                    gc.collect()
                    torch.cuda.empty_cache()
                print(
                    f"    [{tag}] {'EZ_v2_native_sm89':25s} batch {bi_idx + 1}/{n_batches} done ({time.time() - t_m0:.1f}s)",
                    flush=True,
                )
        finally:
            model.config._attn_implementation = prev_impl
            ALL_ATTENTION_FUNCTIONS.pop("ez_v2_native", None)
        return outputs

    # ---- [1/3] WikiText-2 sink=0 PPL ----
    print("  [1/3] WikiText-2 sink=0 PPL (512/2K/4K/8K + Val-2K)...", flush=True)
    wt2_res: dict[str, dict[str, float]] = {}
    for m_name in ("TurboQuant_k2v2_centered", "E8_KV_k2v2_centered", "EZ_v2_native_sm89"):
        if m_name == "EZ_v2_native_sm89":
            p_map = eval_ez_wt2([512, 2048, 4096, 8192])
            p_val = eval_ez_wt2([2048], token_source=val_ids)
        else:
            p_map = eval_centered_wt2(m_name, [512, 2048, 4096, 8192])
            p_val = eval_centered_wt2(m_name, [2048], token_source=val_ids)
        p_map["holdout_val_2048"] = p_val["ctx_2048"]
        wt2_res[m_name] = p_map
        print(f"    WT2 sink=0 {m_name:25s}: {p_map}", flush=True)

    # ---- [2/3] ARC-Challenge (n=200, sink=0) ----
    arc_res: dict[str, Any] = {}
    if arc_n > 0:
        print(f"  [2/3] ARC-Challenge (n={arc_n}, sink=0, paired 3-way)...", flush=True)
        ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        arc_prompts, arc_gold = [], []
        for i in range(min(arc_n, len(ds_arc))):
            row = ds_arc[i]
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            opts = "\n".join(f"{lb}. {tx}" for lb, tx in zip(labels, texts, strict=True))
            arc_prompts.append(
                f"Question: {row['question']}\n{opts}\nAnswer with the single letter only.\nAnswer:"
            )
            arc_gold.append(str(row["answerKey"]).strip().upper())

        def _score_arc(preds: list[str]) -> np.ndarray:
            arr = np.zeros(len(preds), dtype=np.int32)
            for idx, txt in enumerate(preds):
                m = re.search(r"\b([A-E1-5])\b", txt.strip().upper())
                ans = m.group(1) if m else (txt.strip()[:1].upper())
                arr[idx] = 1 if ans == arc_gold[idx] else 0
            return arr

        a_tq = _score_arc(generate_centered(arc_prompts, "TurboQuant_k2v2_centered", 6, 32, "ARC"))
        a_e8 = _score_arc(generate_centered(arc_prompts, "E8_KV_k2v2_centered", 6, 32, "ARC"))
        a_ez = _score_arc(generate_ez_native(arc_prompts, 6, 32, "ARC"))
        arc_res = {
            "n": len(arc_prompts),
            "turboquant_centered_acc": round(float(a_tq.mean()), 4),
            "e8_kv_centered_acc": round(float(a_e8.mean()), 4),
            "ez_v2_native_acc": round(float(a_ez.mean()), 4),
            "ez_vs_tq_centered": _paired_summary(a_ez, a_tq),
            "ez_vs_e8_centered": _paired_summary(a_ez, a_e8),
            "e8_vs_tq_centered": _paired_summary(a_e8, a_tq),
            "per_question_correct": {
                "turboquant_centered": a_tq.tolist(),
                "e8_kv_centered": a_e8.tolist(),
                "ez_v2_native": a_ez.tolist(),
            },
        }
        print(
            f"    ARC-C (n={len(arc_prompts)}): TQ+Rm={arc_res['turboquant_centered_acc']:.4f} | "
            f"E8+Rm={arc_res['e8_kv_centered_acc']:.4f} | EZ-v2={arc_res['ez_v2_native_acc']:.4f} | "
            f"EZ vs TQ={arc_res['ez_vs_tq_centered']['diff_pp']:+.2f}pp (p={arc_res['ez_vs_tq_centered']['mcnemar_p']}) | "
            f"EZ vs E8={arc_res['ez_vs_e8_centered']['diff_pp']:+.2f}pp (p={arc_res['ez_vs_e8_centered']['mcnemar_p']})",
            flush=True,
        )

    # ---- [3/3] GSM8K (n=128, sink=0, 512-tok greedy) ----
    gsm_res: dict[str, Any] = {}
    if gsm8k_n > 0:
        print(f"  [3/3] GSM8K (n={gsm8k_n}, 512-tok greedy, sink=0, paired 3-way)...", flush=True)
        ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
        gsm_prompts, gsm_gold = [], []
        for i in range(min(gsm8k_n, len(ds_gsm))):
            q_txt = str(ds_gsm[i]["question"])
            a_txt = str(ds_gsm[i]["answer"])
            m = re.search(r"####\s*([^\n]+)", a_txt)
            gold = _normalize_num_str(m.group(1) if m else a_txt.split()[-1])
            gsm_prompts.append(
                f"Solve the following math problem step by step and end with '#### <number>'.\n\nQuestion: {q_txt}\nAnswer:"
            )
            gsm_gold.append(gold)

        def _score_gsm(preds: list[str]) -> np.ndarray:
            arr = np.zeros(len(preds), dtype=np.int32)
            for idx, txt in enumerate(preds):
                m_h = re.findall(r"####\s*([-+]?[\d,\.]+)", txt)
                if m_h:
                    pred = _normalize_num_str(m_h[-1])
                else:
                    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", txt)
                    pred = _normalize_num_str(nums[-1]) if nums else ""
                arr[idx] = 1 if pred == gsm_gold[idx] else 0
            return arr

        c_tq = _score_gsm(
            generate_centered(gsm_prompts, "TurboQuant_k2v2_centered", 512, 16, "GSM8K")
        )
        c_e8 = _score_gsm(generate_centered(gsm_prompts, "E8_KV_k2v2_centered", 512, 16, "GSM8K"))
        c_ez = _score_gsm(generate_ez_native(gsm_prompts, 512, 16, "GSM8K"))
        gsm_res = {
            "n": len(gsm_prompts),
            "turboquant_centered_acc": round(float(c_tq.mean()), 4),
            "e8_kv_centered_acc": round(float(c_e8.mean()), 4),
            "ez_v2_native_acc": round(float(c_ez.mean()), 4),
            "ez_vs_tq_centered": _paired_summary(c_ez, c_tq),
            "ez_vs_e8_centered": _paired_summary(c_ez, c_e8),
            "e8_vs_tq_centered": _paired_summary(c_e8, c_tq),
            "per_question_correct": {
                "turboquant_centered": c_tq.tolist(),
                "e8_kv_centered": c_e8.tolist(),
                "ez_v2_native": c_ez.tolist(),
            },
        }
        print(
            f"    GSM8K (n={len(gsm_prompts)}): TQ+Rm={gsm_res['turboquant_centered_acc']:.4f} | "
            f"E8+Rm={gsm_res['e8_kv_centered_acc']:.4f} | EZ-v2={gsm_res['ez_v2_native_acc']:.4f} | "
            f"EZ vs TQ={gsm_res['ez_vs_tq_centered']['diff_pp']:+.2f}pp (p={gsm_res['ez_vs_tq_centered']['mcnemar_p']}) | "
            f"EZ vs E8={gsm_res['ez_vs_e8_centered']['diff_pp']:+.2f}pp (p={gsm_res['ez_vs_e8_centered']['mcnemar_p']})",
            flush=True,
        )

    peak_mib = float(torch.cuda.max_memory_allocated() / (1024.0**2))
    if peak_mib > 12288.0:
        raise RuntimeError(f"{model_name} exceeded 12 GiB VRAM cap: {peak_mib:.1f} MiB")

    return {
        "model": model_name,
        "head_dim": hd,
        "sink_keep": 0,
        "decontamination_overlaps": dec_ov,
        "peak_vram_allocated_mib": round(peak_mib, 1),
        "vram_cap_12gib_pass": peak_mib <= 12288.0,
        "exact_bytes": bytes_map,
        "wikitext2_sink0": wt2_res,
        "arc_challenge": arc_res,
        "gsm8k": gsm_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="EZ-Lattice v2.0 Apples-to-Apples Centered Baseline Ablation"
    )
    parser.add_argument("--gsm8k-n", type=int, default=128)
    parser.add_argument("--arc-n", type=int, default=200)
    parser.add_argument("--qwen7b-max-mib", type=str, default="10200MiB")
    args = parser.parse_args()

    t0 = time.time()
    qgate: dict[str, Any] = {}
    for _attempt in range(6):
        qgate = check_gpu_quiescence(min_free_mib=10000, max_sm_pct=5)
        if qgate.get("quiescent", False):
            break
        time.sleep(3.0)
    if not qgate.get("quiescent", False):
        print(json.dumps(qgate, indent=2))
        raise SystemExit("ABORT: GPU quiescence gate FAILED.")

    dev = torch.device("cuda:0")
    e8_cb_t = torch.from_numpy(get_e8_spherical_256().astype(np.float32)).to(dev).contiguous()
    bridge = NvrtcKVv2Bridge()
    try:
        nve8_parity = verify_nve8_ue5m3_gpu_parity(bridge, dev)
        print(f"[PARITY] GPU bijective NV-E8 + UE5M3 helper PASS: {nve8_parity}", flush=True)

        # Run SmolLM2-1.7B first (~3 min) so we get fast early validation, then Qwen2.5-7B-Instruct!
        smol_res = run_model_centered_ablation(
            "HuggingFaceTB/SmolLM2-1.7B",
            bridge,
            e8_cb_t,
            dev,
            gsm8k_n=0,
            arc_n=args.arc_n,
            max_gpu_mib=args.qwen7b_max_mib,
        )
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        qwen7b_res = run_model_centered_ablation(
            "Qwen/Qwen2.5-7B-Instruct",
            bridge,
            e8_cb_t,
            dev,
            gsm8k_n=args.gsm8k_n,
            arc_n=args.arc_n,
            max_gpu_mib=args.qwen7b_max_mib,
        )
    finally:
        bridge.close()
        gc.collect()
        torch.cuda.empty_cache()

    report = {
        "schema_version": "ez_lattice_v2_centered_baseline_ablation_v1",
        "elapsed_sec": round(time.time() - t0, 1),
        "gpu_quiescence_gate": qgate,
        "gpu_nve8_ue5m3_parity": nve8_parity,
        "smollm2_1p7b": smol_res,
        "qwen25_7b_instruct": qwen7b_res,
    }
    out_p = ROOT / "results" / "v2_centered_baseline_ablation.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        f"\nCENTERED BASELINE ABLATION COMPLETE ({report['elapsed_sec']}s) -> {out_p}", flush=True
    )


if __name__ == "__main__":
    main()
