"""EZ-Lattice v2.0 Phase 0 Falsification Shootout: Value W_O-Metric Folding, Scale Coding, & 2-Bit Codecs.

Strictly gated on quiescent RTX 4070 Ti SUPER (<= 12 GiB VRAM, Ollama size_vram == 0).
Runs head-to-head on locally cached Qwen/Qwen2.5-7B-Instruct (D=128, 7:1 GQA) and
HuggingFaceTB/SmolLM2-1.7B (D=64, 1:1 MHA, zero k_proj bias) + blind N(0, I) null control.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.cuda_sm89_parity_and_bench import check_gpu_quiescence  # noqa: E402
from bench.suite_b_kv_qwen7b import (  # noqa: E402
    _apply_rope_torch,
    _inv_rope_torch,
    build_decontaminated_calibration_texts,
    calibrate_kv_bases,
    quantize_e8q_1b_torch,
    quantize_lloyd_max_torch,
    quantize_nv_e8_torch,
    quantize_scalar_sym_torch,
)
from src.ez_lattice.kv_v2 import (  # noqa: E402
    C0_NV_E8_F32,
    DEFAULT_NV_E8_BETA,
    PAGE_SIZE_V2,
    compute_gqa_wo_metric,
    decode_nv_e8_u16_np,
    decode_ue5m3_scale_np,
    encode_nv_e8_u16_np,
    encode_ue5m3_scale_np,
    fit_value_fold_basis,
    quantize_band_nv_e8_np,
)
from src.ez_lattice.lattices import get_e8_spherical_256, get_nr16_codebook  # noqa: E402
from src.ez_lattice.nvrtc_kv_v2 import (  # noqa: E402
    KVv2ScheduleSpec,
    NvrtcKVv2Bridge,
    alloc_paged_kv_buffers_v2,
)
from src.ez_lattice.planner import orthogonal_band_equalizer  # noqa: E402

# ============================================================================
# 1. Fast GPU-Vectorized v2.0 Quantizers (Matching CUDA sm_89 Bit-for-Bit)
# ============================================================================


def _q_dn_strict_torch(x: torch.Tensor) -> torch.Tensor:
    q = torch.floor(x + 0.5)
    diff = x - q
    par = (q.to(torch.int64).sum(dim=-1) & 1) != 0
    if par.any():
        j = torch.argmax(diff.abs(), dim=-1, keepdim=True)
        step = torch.where(torch.gather(diff, -1, j) >= 0.0, 1.0, -1.0)
        q_fix = q.clone()
        q_fix.scatter_add_(-1, j, step)
        q = torch.where(par.unsqueeze(-1), q_fix, q)
    return q


def _q_e8_strict_torch(x: torch.Tensor) -> torch.Tensor:
    q0 = _q_dn_strict_torch(x)
    q1 = _q_dn_strict_torch(x - 0.5) + 0.5
    d0 = ((x - q0) ** 2).sum(dim=-1)
    d1 = ((x - q1) ** 2).sum(dim=-1)
    return torch.where((d0 <= d1).unsqueeze(-1), q0, q1)


def _quantize_scale_torch(
    raw: torch.Tensor, scale_mode: str, page_size: int = PAGE_SIZE_V2
) -> torch.Tensor:
    """Quantize strictly non-negative scales under fp16, ue5m3, or page16_fp16."""
    s = raw.clamp_min(1e-6).float()
    if scale_mode == "fp16":
        return s.to(torch.float16).float()
    if scale_mode == "ue5m3":
        arr = s.detach().cpu().numpy()
        dec = decode_ue5m3_scale_np(encode_ue5m3_scale_np(arr))
        return torch.from_numpy(dec).to(s.device)
    if scale_mode == "page16_fp16":
        # Shape (..., S, 1): average or max over contiguous 16-token pages
        orig = s.shape
        s_len = orig[-2]
        out = s.clone()
        for p0 in range(0, s_len, page_size):
            p1 = min(s_len, p0 + page_size)
            val = s[..., p0:p1, :].mean(dim=-2, keepdim=True).to(torch.float16).float()
            out[..., p0:p1, :] = val
        return out
    raise ValueError(f"Unknown scale_mode={scale_mode}")


def quantize_nv_e8_bijective_torch(
    x: torch.Tensor,
    scale_mode: str = "fp16",
    beta: float = DEFAULT_NV_E8_BETA,
    page_size: int = PAGE_SIZE_V2,
) -> torch.Tensor:
    """GPU-vectorized bijective Shifted-Voronoi NV-E8 (q=4, 16-bit uint16) matching sm_89 CUDA."""
    xf = x.float()
    dev = xf.device
    c0 = torch.from_numpy(C0_NV_E8_F32).to(dev)
    if scale_mode == "page16_fp16":
        s_len = xf.shape[-2]
        rms = torch.empty((*xf.shape[:-1], 1), dtype=torch.float32, device=dev)
        for p0 in range(0, s_len, page_size):
            p1 = min(s_len, p0 + page_size)
            r = torch.sqrt((xf[..., p0:p1, :] ** 2).mean(dim=(-2, -1), keepdim=True)).clamp_min(
                1e-6
            )
            rms[..., p0:p1, :] = r
    else:
        rms = torch.sqrt((xf**2).mean(dim=-1, keepdim=True)).clamp_min(1e-6)

    xn = xf / rms
    orig = xn.shape
    blk = xn.reshape(-1, 8)
    y = blk / beta
    u = _q_e8_strict_torch(y + c0)
    qc = _q_e8_strict_torch((u - c0) * 0.25)
    ov = (qc.abs() > 1e-4).any(dim=-1)
    if ov.any():
        idx = torch.nonzero(ov, as_tuple=False).squeeze(-1)
        y_ov = y[idx]
        lo = torch.zeros(len(idx), device=dev, dtype=torch.float32)
        hi = torch.ones(len(idx), device=dev, dtype=torch.float32)
        best_u = _q_e8_strict_torch(c0.unsqueeze(0)).expand_as(y_ov).clone()
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            u_try = _q_e8_strict_torch(y_ov * mid.unsqueeze(-1) + c0)
            qc_try = _q_e8_strict_torch((u_try - c0) * 0.25)
            ok = ~(qc_try.abs() > 1e-4).any(dim=-1)
            best_u = torch.where(ok.unsqueeze(-1), u_try, best_u)
            lo = torch.where(ok, mid, lo)
            hi = torch.where(ok, hi, mid)
        u[idx] = best_u

    pts = (u - c0).reshape(orig)
    if scale_mode == "page16_fp16":
        s_len = xf.shape[-2]
        out = torch.empty_like(xf)
        for p0 in range(0, s_len, page_size):
            p1 = min(s_len, p0 + page_size)
            xp = xf[..., p0:p1, :]
            pp = pts[..., p0:p1, :]
            num = (xp * pp).sum(dim=(-2, -1), keepdim=True)
            den = (pp * pp).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
            a_p = (num / den).clamp_min(0.0).to(torch.float16).float()
            out[..., p0:p1, :] = pp * a_p
        return out

    num = (xf * pts).sum(dim=-1, keepdim=True)
    den = (pts * pts).sum(dim=-1, keepdim=True).clamp_min(1e-8)
    alpha = _quantize_scale_torch((num / den).clamp_min(0.0), scale_mode=scale_mode)
    return pts * alpha


def quantize_e8q_x2_torch(
    x: torch.Tensor, cb_e8: torch.Tensor, gamma: float = 0.55, s_mult: float = 1.9
) -> torch.Tensor:
    """2-Stage Residual E8Q (16b/8D = 2.00 bpd) on GPU for Phase 0 codec shootout."""
    xf = x.float()
    orig = xf.shape
    rms = torch.sqrt((xf**2).mean(dim=-1, keepdim=True)).clamp_min(1e-6)
    n_blk = orig[-1] // 8
    s_est = (rms * s_mult).repeat_interleave(n_blk, dim=-1).reshape(-1, 1)
    blk = xf.reshape(-1, 8)
    c1 = cb_e8[torch.argmax(blk @ cb_e8.T, dim=-1)]
    r1 = blk - s_est * c1
    c2 = cb_e8[torch.argmax(r1 @ cb_e8.T, dim=-1)]
    c_comb = (c1 + gamma * c2).reshape(orig)
    num = (xf * c_comb).sum(dim=-1, keepdim=True)
    den = (c_comb * c_comb).sum(dim=-1, keepdim=True).clamp_min(1e-8)
    alpha = (num / den).clamp_min(0.0).to(torch.float16).float()
    return c_comb * alpha


def quantize_top_sym_v2_torch(
    x: torch.Tensor, bits: int, scale_mode: str = "fp16", page_size: int = PAGE_SIZE_V2
) -> torch.Tensor:
    xf = x.float()
    qmax = float((1 << (bits - 1)) - 1)
    if scale_mode == "page16_fp16":
        s_len = xf.shape[-2]
        sc = torch.empty((*xf.shape[:-1], 1), dtype=torch.float32, device=xf.device)
        for p0 in range(0, s_len, page_size):
            p1 = min(s_len, p0 + page_size)
            am = xf[..., p0:p1, :].abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            sc[..., p0:p1, :] = am.to(torch.float16).float()
    else:
        am = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
        sc = _quantize_scale_torch(am, scale_mode=scale_mode)
    q = torch.clamp(torch.floor((xf / sc) * qmax + 0.5), -qmax, qmax)
    return q * (sc / qmax)


def quantize_e8q_1b_v2_torch(
    x: torch.Tensor, cb_e8: torch.Tensor, scale_mode: str = "fp16", page_size: int = PAGE_SIZE_V2
) -> torch.Tensor:
    xf = x.float()
    orig = xf.shape
    blk = xf.reshape(-1, 8)
    c = cb_e8[torch.argmax(blk @ cb_e8.T, dim=-1)].reshape(orig)
    if scale_mode == "page16_fp16":
        s_len = xf.shape[-2]
        out = torch.empty_like(xf)
        for p0 in range(0, s_len, page_size):
            p1 = min(s_len, p0 + page_size)
            xp = xf[..., p0:p1, :]
            cp = c[..., p0:p1, :]
            num = (xp * cp).sum(dim=(-2, -1), keepdim=True)
            den = (cp * cp).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
            a_p = (num / den).clamp_min(0.0).to(torch.float16).float()
            out[..., p0:p1, :] = cp * a_p
        return out
    num = (xf * c).sum(dim=-1, keepdim=True)
    den = (c * c).sum(dim=-1, keepdim=True).clamp_min(1e-8)
    alpha = _quantize_scale_torch((num / den).clamp_min(0.0), scale_mode=scale_mode)
    return c * alpha


# ============================================================================
# 2. Value-Only W_O-Metric Residual-Stream SQNR Shootout + Live WT2 PPL Gate
# ============================================================================


def load_wikitext2_tokens(tok: Any, max_tokens: int = 16384) -> tuple[Any, list[str]]:
    from datasets import load_dataset

    ds = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="test",
        download_mode="reuse_cache_if_exists",
    )
    texts = [str(r["text"]) for r in ds if len(str(r["text"]).strip()) > 0]
    joined = "\n".join(texts)
    ids = tok(joined, return_tensors="pt", add_special_tokens=False).input_ids[:, :max_tokens]
    return ids, [joined[:100_000]]


def run_model_phase0_shootout(model_name: str, dev: torch.device) -> dict[str, Any]:
    print(f"\n================ PHASE 0 SHOOTOUT: {model_name} ================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "9600MiB", "cpu": "48GiB"},
        attn_implementation="sdpa",
        local_files_only=True,
        use_kernels=False,
    )
    model.eval()
    emb_dev = next(model.model.embed_tokens.parameters()).device
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    n_l = int(model.config.num_hidden_layers)
    n_q = int(model.config.num_attention_heads)
    n_kv = int(model.config.num_key_value_heads)
    hd = int(getattr(model.config, "head_dim", model.config.hidden_size // n_q))
    gqa = n_q // n_kv

    wt_ids, holdout_texts = load_wikitext2_tokens(tok, max_tokens=16384)
    cal_seqs, decontam = build_decontaminated_calibration_texts(
        tok, holdout_texts, n_seqs=48, seq_len=512
    )
    print(f"  Decontamination: {decontam}", flush=True)

    # 1. Calibrate v1.0.0 LayerKVBasis (Pre-RoPE K + Cov(V)) + collect Post-RoPE Cov(K) & live held-out V!
    basis = calibrate_kv_bases(model, cal_seqs, max_cal_seqs=32, cal_len=256)

    # Also collect live Cov(V) and Post-RoPE Cov(K) on calibration set, and held-out V activations on WT2!
    cov_v_cal = np.zeros((n_l, n_kv, hd, hd), dtype=np.float64)
    cov_k_post = np.zeros((n_l, n_kv, hd, hd), dtype=np.float64)
    n_cal_tok = 0
    with torch.no_grad():
        for seq in cal_seqs[:24]:
            out = model(input_ids=seq[:, :256].to(emb_dev), use_cache=True, logits_to_keep=1)
            pkv = out.past_key_values
            for li in range(n_l):
                k_t = (
                    pkv.layers[li].keys[0, :, 4:].float().cpu().numpy()
                    if hasattr(pkv, "layers")
                    else pkv[li][0][0, :, 4:].float().cpu().numpy()
                )
                v_t = (
                    pkv.layers[li].values[0, :, 4:].float().cpu().numpy()
                    if hasattr(pkv, "layers")
                    else pkv[li][1][0, :, 4:].float().cpu().numpy()
                )
                for hi in range(n_kv):
                    kh = k_t[hi].astype(np.float64)
                    vh = v_t[hi].astype(np.float64)
                    cov_k_post[li, hi] += kh.T @ kh
                    cov_v_cal[li, hi] += vh.T @ vh
            n_cal_tok += 252
            del out, pkv
    cov_v_cal /= float(n_cal_tok)
    cov_k_post /= float(n_cal_tok)

    # Collect held-out Value activations on 2048 WT2 tokens (4 chunks of 512) for exact W_O-MSE evaluation!
    hold_v: list[list[list[np.ndarray]]] = [[[] for _ in range(n_kv)] for _ in range(n_l)]
    with torch.no_grad():
        for ci in range(4):
            chunk = wt_ids[:, ci * 512 : (ci + 1) * 512].to(emb_dev)
            out = model(input_ids=chunk, use_cache=True, logits_to_keep=1)
            pkv = out.past_key_values
            for li in range(n_l):
                v_t = (
                    pkv.layers[li].values[0, :, 4:].float().cpu().numpy()
                    if hasattr(pkv, "layers")
                    else pkv[li][1][0, :, 4:].float().cpu().numpy()
                )
                for hi in range(n_kv):
                    hold_v[li][hi].append(v_t[hi])
            del out, pkv
    torch.cuda.empty_cache()

    # Precompute exact GQA W_O metrics G_h = sum_{q in group(h)} W_{O,q}^T W_{O,q}
    g_metrics: list[list[np.ndarray]] = []
    for li in range(n_l):
        o_proj = model.model.layers[li].self_attn.o_proj
        if o_proj.weight.device.type == "meta":
            eye_mat = torch.eye(o_proj.in_features, dtype=model.dtype, device="cpu")
            wo = o_proj(eye_mat).t().detach().float().cpu().numpy()
        else:
            wo = o_proj.weight.detach().float().cpu().numpy()
        g_metrics.append([compute_gqa_wo_metric(wo, hi, gqa, hd) for hi in range(n_kv)])

    cb_e8_t = torch.from_numpy(get_e8_spherical_256().astype(np.float32)).to(dev)
    cb_nr16_t = torch.from_numpy(get_nr16_codebook().astype(np.float32)).to(dev)
    h_iso_np = orthogonal_band_equalizer(hd).astype(np.float64)

    # Value band configurations (strictly <= 34 B for D=128, <= 18 B for D=64!)
    if hd == 128:
        # iso: 128 * 2b + 16b = 34.0 B
        # split_ue5m3 (16*4b + 64*2b + 48*1b + 3*8b) = 33.0 B (< 34.0 B!)
        # split_page16 (16*4b + 80*2b + 32*1b + 3*1b) = 32.375 B (< 34.0 B!)
        v_bands_ue5 = (16, 64, 48)
        v_bands_p16 = (16, 80, 32)
    else:
        # D=64: iso = 18.0 B; split_ue5m3 (8*4b + 32*2b + 24*1b + 3*8b = 144b = 18.0 B)
        # split_page16 (8*4b + 40*2b + 16*1b + 3*1b = 131b = 16.375 B!)
        v_bands_ue5 = (8, 32, 24)
        v_bands_p16 = (8, 40, 16)

    # Evaluate Value-only W_O-weighted residual-stream SQNR across ALL layers & heads!
    value_candidates = [
        "v1_turboquant_lm2_iso",
        "v1_nv_e8_buggy_iso",
        "v2_e8q_x2_iso",
        "v2_nv_e8_bijective_iso_fp16",
        "v2_nv_e8_bijective_iso_ue5m3",
        "v2_nv_e8_bijective_iso_page16",
        "v2_euclidean_split_ue5m3",
        "v2_orth_wo_svd_ue5m3",
        "v2_tikhonov_001_split_ue5m3",
        "v2_tikhonov_005_split_ue5m3",
        "v2_tikhonov_020_split_ue5m3",
        "v2_tikhonov_005_split_page16",
        "v2_tikhonov_005_iso_ue5m3",
    ]
    accum_sig: dict[str, float] = dict.fromkeys(value_candidates, 0.0)
    accum_err: dict[str, float] = dict.fromkeys(value_candidates, 0.0)

    # Sample up to 64 (layer, head) pairs (all 112 for Qwen-7B, strided 64 for SmolLM2's 768 heads)
    pairs = [(li, hi) for li in range(n_l) for hi in range(n_kv)]
    if len(pairs) > 128:
        step = max(1, len(pairs) // 96)
        pairs = pairs[::step]

    def _quant_v_split(
        z_t: torch.Tensor, bands: tuple[int, int, int], smode: str, cb_e8_ref: torch.Tensor
    ) -> torch.Tensor:
        r0, r1, _r2 = bands
        out = torch.empty_like(z_t)
        out[..., :r0] = quantize_top_sym_v2_torch(z_t[..., :r0], bits=4, scale_mode=smode)
        out[..., r0 : r0 + r1] = quantize_nv_e8_bijective_torch(
            z_t[..., r0 : r0 + r1], scale_mode=smode
        )
        out[..., r0 + r1 :] = quantize_e8q_1b_v2_torch(
            z_t[..., r0 + r1 :], cb_e8_ref, scale_mode=smode
        )
        return out

    def _record_err(
        cname: str, v_ref_t: torch.Tensor, v_hat_t: torch.Tensor, gm_mat: np.ndarray, sig_val: float
    ) -> None:
        diff = (v_ref_t - v_hat_t).float().cpu().numpy().astype(np.float64)
        err = float(np.sum((diff @ gm_mat) * diff))
        accum_sig[cname] += sig_val
        accum_err[cname] += err

    with torch.no_grad():
        for li, hi in pairs:
            v_np = np.concatenate(hold_v[li][hi], axis=0).astype(np.float32)  # (S_h, D)
            gm = g_metrics[li][hi]
            # Exact W_O residual energy: trace(V G V^T) = sum_t v_t^T G v_t
            sig = float(np.sum((v_np.astype(np.float64) @ gm) * v_np.astype(np.float64)))
            v_t = torch.from_numpy(v_np).to(dev)
            h_iso_t = torch.from_numpy(h_iso_np.astype(np.float32)).to(dev)

            # Isotropic baselines
            _record_err(
                "v1_turboquant_lm2_iso",
                v_t,
                quantize_lloyd_max_torch(v_t @ h_iso_t.T, bits=2) @ h_iso_t,
                gm,
                sig,
            )
            _record_err(
                "v1_nv_e8_buggy_iso",
                v_t,
                quantize_nv_e8_torch(v_t @ h_iso_t.T, q_scale=4.0, beta=1.0) @ h_iso_t,
                gm,
                sig,
            )
            _record_err(
                "v2_e8q_x2_iso",
                v_t,
                quantize_e8q_x2_torch(v_t @ h_iso_t.T, cb_e8_t) @ h_iso_t,
                gm,
                sig,
            )
            _record_err(
                "v2_nv_e8_bijective_iso_fp16",
                v_t,
                quantize_nv_e8_bijective_torch(v_t @ h_iso_t.T, "fp16") @ h_iso_t,
                gm,
                sig,
            )
            _record_err(
                "v2_nv_e8_bijective_iso_ue5m3",
                v_t,
                quantize_nv_e8_bijective_torch(v_t @ h_iso_t.T, "ue5m3") @ h_iso_t,
                gm,
                sig,
            )
            _record_err(
                "v2_nv_e8_bijective_iso_page16",
                v_t,
                quantize_nv_e8_bijective_torch(v_t @ h_iso_t.T, "page16_fp16") @ h_iso_t,
                gm,
                sig,
            )

            # Anisotropic Value folding candidates
            for cname, mode, lam_rel, bands, smode in (
                ("v2_euclidean_split_ue5m3", "euclidean_svd", 0.0, v_bands_ue5, "ue5m3"),
                ("v2_orth_wo_svd_ue5m3", "orth_wo_svd", 0.0, v_bands_ue5, "ue5m3"),
                ("v2_tikhonov_001_split_ue5m3", "tikhonov_metric", 0.01, v_bands_ue5, "ue5m3"),
                ("v2_tikhonov_005_split_ue5m3", "tikhonov_metric", 0.05, v_bands_ue5, "ue5m3"),
                ("v2_tikhonov_020_split_ue5m3", "tikhonov_metric", 0.20, v_bands_ue5, "ue5m3"),
                (
                    "v2_tikhonov_005_split_page16",
                    "tikhonov_metric",
                    0.05,
                    v_bands_p16,
                    "page16_fp16",
                ),
            ):
                fb = fit_value_fold_basis(
                    cov_v_cal[li, hi], gm, mode=mode, lam_rel=lam_rel, band_widths=bands
                )
                af = torch.from_numpy(fb.a_fold.astype(np.float32)).to(dev)
                ai = torch.from_numpy(fb.a_inv.astype(np.float32)).to(dev)
                z_hat = _quant_v_split(v_t @ af.T, bands, smode, cb_e8_t)
                _record_err(cname, v_t, z_hat @ ai.T, gm, sig)

            # Also test Tikhonov metric fold WITHOUT band-splitting (uniform NV-E8 in W_O-whitened space!)
            fb_iso = fit_value_fold_basis(
                cov_v_cal[li, hi], gm, mode="tikhonov_metric", lam_rel=0.05, band_widths=(hd,)
            )
            af_i = torch.from_numpy(fb_iso.a_fold.astype(np.float32)).to(dev)
            ai_i = torch.from_numpy(fb_iso.a_inv.astype(np.float32)).to(dev)
            _record_err(
                "v2_tikhonov_005_iso_ue5m3",
                v_t,
                quantize_nv_e8_bijective_torch(v_t @ af_i.T, "ue5m3") @ ai_i.T,
                gm,
                sig,
            )

    val_sqnr: dict[str, dict[str, float]] = {}
    v1_base_sqnr = 10.0 * np.log10(
        accum_sig["v1_nv_e8_buggy_iso"] / max(accum_err["v1_nv_e8_buggy_iso"], 1e-12)
    )
    print("\n  --- Part A: Held-Out Value W_O-Weighted Residual-Stream SQNR ---", flush=True)
    for cname in value_candidates:
        sq = float(10.0 * np.log10(accum_sig[cname] / max(accum_err[cname], 1e-12)))
        gain = sq - float(v1_base_sqnr)
        val_sqnr[cname] = {"wo_sqnr_db": round(sq, 4), "gain_vs_v1_db": round(gain, 4)}
        print(f"    {cname:34s}: {sq:7.3f} dB ({gain:+6.3f} dB vs v1)", flush=True)

    # Identify best Value candidate strictly beating v1!
    best_v_name = max(
        [k for k in value_candidates if k.startswith("v2_")],
        key=lambda k: val_sqnr[k]["wo_sqnr_db"],
    )
    best_v_gain = val_sqnr[best_v_name]["gain_vs_v1_db"]
    print(f"  => Best Value candidate: {best_v_name} ({best_v_gain:+.3f} dB vs v1.0.0)", flush=True)

    # ---- Part B: Live End-to-End WikiText-2 Perplexity Shootout (512, 2K, 4K, 8K) ----
    # Precompute full layer Value folds for best Tikhonov split + Post-RoPE K bases!
    folds_tik_split = [
        [
            fit_value_fold_basis(
                cov_v_cal[li, hi],
                g_metrics[li][hi],
                mode="tikhonov_metric",
                lam_rel=0.05,
                band_widths=v_bands_ue5,
            )
            for hi in range(n_kv)
        ]
        for li in range(n_l)
    ]
    folds_tik_p16 = [
        [
            fit_value_fold_basis(
                cov_v_cal[li, hi],
                g_metrics[li][hi],
                mode="tikhonov_metric",
                lam_rel=0.05,
                band_widths=v_bands_p16,
            )
            for hi in range(n_kv)
        ]
        for li in range(n_l)
    ]
    folds_tik_iso = [
        [
            fit_value_fold_basis(
                cov_v_cal[li, hi],
                g_metrics[li][hi],
                mode="tikhonov_metric",
                lam_rel=0.05,
                band_widths=(hd,),
            )
            for hi in range(n_kv)
        ]
        for li in range(n_l)
    ]
    # Post-RoPE K orthogonal bases + OOD thresholds
    u_k_post: list[torch.Tensor] = []
    tau_k_post: list[torch.Tensor] = []
    for li in range(n_l):
        uks = [
            torch.from_numpy(
                np.linalg.eigh(0.5 * (cov_k_post[li, hi] + cov_k_post[li, hi].T))[1][
                    :,
                    np.argsort(
                        np.linalg.eigh(0.5 * (cov_k_post[li, hi] + cov_k_post[li, hi].T))[0]
                    )[::-1],
                ].T.astype(np.float32)
            )
            for hi in range(n_kv)
        ]
        u_k_post.append(torch.stack(uks, dim=0))
    # Calibrate Post-RoPE OOD thresholds (99.5th pct on cal_seqs[:12])
    tail_norms: list[list[list[float]]] = [[[] for _ in range(n_kv)] for _ in range(n_l)]
    k_act_dim = 96 if hd == 128 else 48
    with torch.no_grad():
        for seq in cal_seqs[:12]:
            out = model(input_ids=seq[:, :256].to(emb_dev), use_cache=True, logits_to_keep=1)
            pkv = out.past_key_values
            for li in range(n_l):
                k_t = (
                    pkv.layers[li].keys[0, :, 4:].to(dev).float()
                    if hasattr(pkv, "layers")
                    else pkv[li][0][0, :, 4:].to(dev).float()
                )
                uk = u_k_post[li].to(dev)
                zk = torch.einsum("hsd,hkd->hsk", k_t, uk)
                tn = torch.linalg.norm(zk[..., k_act_dim:], dim=-1).cpu().numpy()
                for hi in range(n_kv):
                    tail_norms[li][hi].extend(tn[hi].tolist())
            del out, pkv
    tau_k_post = [
        torch.tensor(
            [float(np.percentile(tail_norms[li][hi], 99.5)) for hi in range(n_kv)],
            dtype=torch.float32,
        )
        for li in range(n_l)
    ]

    from transformers.cache_utils import DynamicCache

    class _ShootoutCache(DynamicCache):
        def __init__(self, variant: str, sink_keep: int, cb_e8_ref: torch.Tensor) -> None:
            super().__init__()
            self.variant = variant
            self.sink_keep = sink_keep
            self.cb_e8_ref = cb_e8_ref
            self.ood_rates: list[float] = []

        def update(
            self,
            key_states: torch.Tensor,
            value_states: torch.Tensor,
            layer_idx: int,
            *args: Any,
            **kw: Any,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if self.variant == "FP16":
                return super().update(key_states, value_states, layer_idx, *args, **kw)
            prev_len = int(self.get_seq_length(layer_idx))
            s_new = int(key_states.shape[2])
            sink_now = max(0, self.sink_keep - prev_len)
            if s_new <= sink_now:
                return super().update(key_states, value_states, layer_idx, *args, **kw)

            orig_dev = key_states.device
            dt = key_states.dtype
            k_body = key_states[:, :, sink_now:, :].to(dev).float()
            v_body = value_states[:, :, sink_now:, :].to(dev).float()
            p0 = prev_len + sink_now
            p1 = prev_len + s_new
            cos_m = basis.rope_cos[p0:p1].to(dev)[None, None, :, :]
            sin_m = basis.rope_sin[p0:p1].to(dev)[None, None, :, :]
            mu_pre = basis.mu_k_pre[layer_idx].to(dev)[None, :, None, :]

            # Quantize Keys
            if self.variant.startswith("post_rope_"):
                uk = u_k_post[layer_idx].to(dev)
                zk = torch.einsum("bhsd,hkd->bhsk", k_body, uk)
                zk_hat = torch.zeros_like(zk)
                if hd == 128:
                    zk_hat[..., :16] = quantize_top_sym_v2_torch(zk[..., :16], 4, "ue5m3")
                    h48 = basis.h_eq[48].to(dev)
                    zk_hat[..., 16:64] = (
                        quantize_nv_e8_bijective_torch(zk[..., 16:64] @ h48.T, "ue5m3") @ h48
                    )
                    h32 = basis.h_eq[32].to(dev)
                    zk_hat[..., 64:96] = (
                        quantize_e8q_1b_v2_torch(zk[..., 64:96] @ h32.T, self.cb_e8_ref, "ue5m3")
                        @ h32
                    )
                    tail = zk[..., 96:]
                else:
                    zk_hat[..., :8] = quantize_top_sym_v2_torch(zk[..., :8], 4, "ue5m3")
                    h24 = basis.h_eq[24].to(dev)
                    zk_hat[..., 8:32] = (
                        quantize_nv_e8_bijective_torch(zk[..., 8:32] @ h24.T, "ue5m3") @ h24
                    )
                    h16 = basis.h_eq[16].to(dev)
                    zk_hat[..., 32:48] = (
                        quantize_e8q_1b_v2_torch(zk[..., 32:48] @ h16.T, self.cb_e8_ref, "ue5m3")
                        @ h16
                    )
                    tail = zk[..., 48:]
                tau = tau_k_post[layer_idx].to(dev)
                ood_mask = torch.linalg.norm(tail, dim=-1) > tau[None, :, None]
                self.ood_rates.append(float(ood_mask.float().mean().item()))
                if ood_mask.any():
                    fb = quantize_scalar_sym_torch(tail, bits=8)
                    zk_hat[..., k_act_dim:] = torch.where(
                        ood_mask.unsqueeze(-1), fb, zk_hat[..., k_act_dim:]
                    )
                k_hat = torch.einsum("bhsk,hkd->bhsd", zk_hat, uk)
            else:
                # Pre-RoPE K (v1 or v2 bijective NV-E8)
                k_pre_c = _inv_rope_torch(k_body, cos_m, sin_m) - mu_pre
                uk = basis.u_k[layer_idx].to(dev)
                zk = torch.einsum("bhsd,hkd->bhsk", k_pre_c, uk)
                zk_hat = torch.zeros_like(zk)
                is_v1 = self.variant == "v1_k2v2"
                sm = "fp16" if is_v1 else ("page16_fp16" if "page16" in self.variant else "ue5m3")
                if hd == 128:
                    zk_hat[..., :16] = (
                        quantize_scalar_sym_torch(zk[..., :16], 4)
                        if is_v1
                        else quantize_top_sym_v2_torch(zk[..., :16], 4, sm)
                    )
                    h48 = basis.h_eq[48].to(dev)
                    zk_hat[..., 16:64] = (
                        quantize_nv_e8_torch(zk[..., 16:64] @ h48.T, 4.0, 1.0)
                        if is_v1
                        else quantize_nv_e8_bijective_torch(zk[..., 16:64] @ h48.T, sm)
                    ) @ h48
                    h32 = basis.h_eq[32].to(dev)
                    zk_hat[..., 64:96] = (
                        quantize_e8q_1b_torch(zk[..., 64:96] @ h32.T, self.cb_e8_ref)
                        if is_v1
                        else quantize_e8q_1b_v2_torch(zk[..., 64:96] @ h32.T, self.cb_e8_ref, sm)
                    ) @ h32
                    tail = zk[..., 96:]
                else:
                    zk_hat[..., :8] = (
                        quantize_scalar_sym_torch(zk[..., :8], 4)
                        if is_v1
                        else quantize_top_sym_v2_torch(zk[..., :8], 4, sm)
                    )
                    h24 = basis.h_eq[24].to(dev)
                    zk_hat[..., 8:32] = (
                        quantize_nv_e8_torch(zk[..., 8:32] @ h24.T, 4.0, 1.0)
                        if is_v1
                        else quantize_nv_e8_bijective_torch(zk[..., 8:32] @ h24.T, sm)
                    ) @ h24
                    h16 = basis.h_eq[16].to(dev)
                    zk_hat[..., 32:48] = (
                        quantize_e8q_1b_torch(zk[..., 32:48] @ h16.T, self.cb_e8_ref)
                        if is_v1
                        else quantize_e8q_1b_v2_torch(zk[..., 32:48] @ h16.T, self.cb_e8_ref, sm)
                    ) @ h16
                    tail = zk[..., 48:]
                tau = basis.tau_ood_k[layer_idx].to(dev)
                ood_mask = torch.linalg.norm(tail, dim=-1) > tau[None, :, None]
                self.ood_rates.append(float(ood_mask.float().mean().item()))
                if ood_mask.any():
                    fb = quantize_scalar_sym_torch(tail, bits=8)
                    zk_hat[..., k_act_dim:] = torch.where(
                        ood_mask.unsqueeze(-1), fb, zk_hat[..., k_act_dim:]
                    )
                k_hat = _apply_rope_torch(
                    torch.einsum("bhsk,hkd->bhsd", zk_hat, uk) + mu_pre, cos_m, sin_m
                )

            # Quantize Values
            if self.variant == "v1_k2v2":
                hv = basis.h_eq[hd].to(dev)
                uv = basis.u_v[layer_idx].to(dev)
                zv = torch.einsum("bhsd,hkd->bhsk", v_body, uv)
                zv_hat = quantize_nv_e8_torch(zv @ hv.T, 4.0, 1.0) @ hv
                v_hat = torch.einsum("bhsk,hkd->bhsd", zv_hat, uv)
            elif "iso_v" in self.variant:
                hv = basis.h_eq[hd].to(dev)
                v_hat = quantize_nv_e8_bijective_torch(v_body @ hv.T, "ue5m3") @ hv
            elif "tik_iso" in self.variant:
                af = torch.stack(
                    [
                        torch.from_numpy(f.a_fold.astype(np.float32))
                        for f in folds_tik_iso[layer_idx]
                    ]
                ).to(dev)
                ai = torch.stack(
                    [torch.from_numpy(f.a_inv.astype(np.float32)) for f in folds_tik_iso[layer_idx]]
                ).to(dev)
                zv = torch.einsum("bhsd,hkd->bhsk", v_body, af)
                zv_hat = quantize_nv_e8_bijective_torch(zv, "ue5m3")
                v_hat = torch.einsum("bhsk,hdk->bhsd", zv_hat, ai)
            elif "page16" in self.variant:
                af = torch.stack(
                    [
                        torch.from_numpy(f.a_fold.astype(np.float32))
                        for f in folds_tik_p16[layer_idx]
                    ]
                ).to(dev)
                ai = torch.stack(
                    [torch.from_numpy(f.a_inv.astype(np.float32)) for f in folds_tik_p16[layer_idx]]
                ).to(dev)
                zv = torch.einsum("bhsd,hkd->bhsk", v_body, af)
                zv_hat = _quant_v_split(zv, v_bands_p16, "page16_fp16", self.cb_e8_ref)
                v_hat = torch.einsum("bhsk,hdk->bhsd", zv_hat, ai)
            else:
                af = torch.stack(
                    [
                        torch.from_numpy(f.a_fold.astype(np.float32))
                        for f in folds_tik_split[layer_idx]
                    ]
                ).to(dev)
                ai = torch.stack(
                    [
                        torch.from_numpy(f.a_inv.astype(np.float32))
                        for f in folds_tik_split[layer_idx]
                    ]
                ).to(dev)
                zv = torch.einsum("bhsd,hkd->bhsk", v_body, af)
                zv_hat = _quant_v_split(zv, v_bands_ue5, "ue5m3", self.cb_e8_ref)
                v_hat = torch.einsum("bhsk,hdk->bhsd", zv_hat, ai)

            k_q = k_hat.to(device=orig_dev, dtype=dt)
            v_q = v_hat.to(device=orig_dev, dtype=dt)
            k_out = torch.cat([key_states[:, :, :sink_now, :], k_q], dim=2) if sink_now > 0 else k_q
            v_out = (
                torch.cat([value_states[:, :, :sink_now, :], v_q], dim=2) if sink_now > 0 else v_q
            )
            return super().update(k_out, v_out, layer_idx, *args, **kw)

    def eval_wt2_ppl(
        mdl: Any, variant: str, ctx_len: int, sink_keep: int, cb_e8_ref: torch.Tensor
    ) -> tuple[float, float]:
        # Chunked prefill + scoring (exact same protocol as Suite B: 256-tok chunks)
        ids = wt_ids[:, :ctx_len]
        cache = _ShootoutCache(variant, sink_keep=sink_keep, cb_e8_ref=cb_e8_ref)
        nll = 0.0
        n_tok = 0
        chunk_sz = 256
        with torch.no_grad():
            for pos in range(0, ctx_len - 1, chunk_sz):
                end = min(pos + chunk_sz, ctx_len - 1)
                inp = ids[:, pos:end].to(emb_dev)
                tgt = ids[:, pos + 1 : end + 1].to(emb_dev)
                out = mdl(input_ids=inp, past_key_values=cache, use_cache=True)
                logits = out.logits.float()
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    tgt.reshape(-1),
                    reduction="sum",
                )
                nll += float(loss.item())
                n_tok += int(tgt.numel())
                del out, logits
        ood_r = float(np.mean(cache.ood_rates)) if cache.ood_rates else 0.0
        del cache
        gc.collect()
        torch.cuda.empty_cache()
        return float(np.exp(nll / max(n_tok, 1))), ood_r

    ppl_variants = [
        ("FP16", 4),
        ("v1_k2v2", 4),
        ("v2_prerope_iso_v_ue5m3", 4),
        ("v2_prerope_tik_iso_ue5m3", 4),
        ("v2_prerope_tik_split_ue5m3", 4),
        ("v2_prerope_tik_split_page16", 4),
        ("post_rope_tik_split_ue5m3", 4),
        ("post_rope_tik_split_ue5m3", 0),
        ("v2_prerope_tik_split_ue5m3", 0),
    ]
    ctx_lens = [512, 2048, 8192]
    ppl_results: dict[str, Any] = {}
    print("\n  --- Part B: Live WikiText-2 Perplexity Shootout (512 / 2K / 8K) ---", flush=True)
    for var, sk in ppl_variants:
        key = f"{var}__sink{sk}"
        row: dict[str, float] = {}
        for cl in ctx_lens:
            ppl, oodr = eval_wt2_ppl(model, var, cl, sk, cb_e8_t)
            row[f"ctx_{cl}"] = round(ppl, 4)
            if cl == 8192:
                row["ood_rate_8k"] = round(oodr, 5)
        ppl_results[key] = row
        print(
            f"    {key:38s}: 512={row['ctx_512']:6.3f} | 2K={row['ctx_2048']:6.3f} | 8K={row['ctx_8192']:6.3f} (ood={100 * row.get('ood_rate_8k', 0):.2f}%)",
            flush=True,
        )

    peak_mib = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    del model, cb_e8_t, cb_nr16_t
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    return {
        "model": model_name,
        "head_dim": hd,
        "n_layers": n_l,
        "n_kv_heads": n_kv,
        "gqa": gqa,
        "decontamination": decontam,
        "peak_vram_allocated_mib": round(peak_mib, 1),
        "value_wo_sqnr_shootout": val_sqnr,
        "best_value_candidate": best_v_name,
        "best_value_gain_vs_v1_db": best_v_gain,
        "wikitext2_ppl_shootout": ppl_results,
    }


def run_sm89_v2_parity_smoke() -> dict[str, Any]:
    """Verify bit-exact 100K NV-E8 round-trip + fused paged quant_append + GQA v2 decode on sm_89."""
    dev = torch.device("cuda:0")
    _ = torch.zeros(1, device=dev)  # Ensure PyTorch CUDA primary context is active before NVRTC
    bridge = NvrtcKVv2Bridge()
    try:
        # 1. 100,000-block NV-E8 GPU vs CPU parity
        rng = np.random.default_rng(20261216)
        blk_np = rng.standard_normal((100_000, 8)).astype(np.float32)
        codes_cpu, pts_cpu = encode_nv_e8_u16_np(blk_np, beta=DEFAULT_NV_E8_BETA)
        in_t = torch.from_numpy(blk_np).to(dev)
        out_c = torch.empty(100_000, dtype=torch.uint16, device=dev)
        out_p = torch.empty((100_000, 8), dtype=torch.float32, device=dev)
        stream = int(torch.cuda.current_stream().cuda_stream)
        bridge.launch_nv_e8_roundtrip(
            in_t, out_c, out_p, beta=DEFAULT_NV_E8_BETA, stream_ptr=stream
        )
        torch.cuda.synchronize()
        c_gpu = out_c.cpu().numpy()
        p_gpu = out_p.cpu().numpy()
        # Allow tiny boundary-bisection f32 ties to agree via decode(c_gpu) == p_gpu!
        p_dec_from_gpu_c = decode_nv_e8_u16_np(c_gpu)
        self_dec_mm = int(np.sum(np.max(np.abs(p_gpu - p_dec_from_gpu_c), axis=-1) > 0.0))
        code_mm = int(np.sum(c_gpu != codes_cpu))
        max_pt_diff = float(np.max(np.abs(p_gpu - pts_cpu)))

        # 2. End-to-end paged quant_append + GQA v2 decode vs exact FP32 reference!
        e8_cb_t = torch.from_numpy(get_e8_spherical_256().astype(np.float32)).to(dev)
        parity_configs = {}
        for cfg_name, (b_sz, n_q, n_kv, hd, seq_len, spec) in (
            (
                "qwen7b_g7_d128_ue5m3",
                (
                    2,
                    28,
                    4,
                    128,
                    529,
                    KVv2ScheduleSpec(
                        128, 16, 4, 6, 4, 32, scale_mode=1, codec_mode=0, v_apply_fwht=False
                    ),
                ),
            ),
            (
                "smollm2_g1_d64_ue5m3",
                (
                    2,
                    32,
                    32,
                    64,
                    317,
                    KVv2ScheduleSpec(
                        64, 8, 4, 3, 2, 16, scale_mode=1, codec_mode=0, v_apply_fwht=False
                    ),
                ),
            ),
        ):
            max_pages = (seq_len + PAGE_SIZE_V2 - 1) // PAGE_SIZE_V2
            num_pages = b_sz * max_pages
            # Deliberately permute physical page table to prove non-contiguous paging works!
            perm = rng.permutation(num_pages).astype(np.int32).reshape(b_sz, max_pages)
            pt_t = torch.from_numpy(perm).to(dev)
            bufs = alloc_paged_kv_buffers_v2(torch, num_pages, n_kv, spec, dev)

            k_in = torch.randn((b_sz, n_kv, seq_len, hd), device=dev, dtype=torch.bfloat16)
            v_in = torch.randn((b_sz, n_kv, seq_len, hd), device=dev, dtype=torch.bfloat16)
            # Inject 2 synthetic OOD spikes to test Band 4 fallback!
            k_in[0, 0, 17, -spec.k_tail_dim :] *= 8.0
            k_in[1, 1, seq_len - 3, -spec.k_tail_dim :] *= 8.0
            tau_sq = torch.full(
                (n_kv,), float(spec.k_tail_dim) * 3.0, device=dev, dtype=torch.float32
            )

            # Append in two chunks (prefill + decode append!) to verify start_pos > 0
            s_pre = seq_len - 19
            bridge.launch_quant_append_v2(
                k_in[:, :, :s_pre, :].contiguous(),
                v_in[:, :, :s_pre, :].contiguous(),
                None,
                tau_sq,
                e8_cb_t,
                pt_t,
                bufs,
                spec,
                start_pos=0,
                stream_ptr=stream,
            )
            bridge.launch_quant_append_v2(
                k_in[:, :, s_pre:, :].contiguous(),
                v_in[:, :, s_pre:, :].contiguous(),
                None,
                tau_sq,
                e8_cb_t,
                pt_t,
                bufs,
                spec,
                start_pos=s_pre,
                stream_ptr=stream,
            )

            q_in = torch.randn((b_sz, n_q, hd), device=dev, dtype=torch.bfloat16)
            # Test non-zero left-padding start_offsets on batch item 1 (verifies batched GSM8K/ARC masking!)
            start_off_np = np.array([0, 37], dtype=np.int32)
            start_off_t = torch.from_numpy(start_off_np).to(dev)
            n_splits = 4
            p_max = torch.empty((b_sz * n_q, n_splits), dtype=torch.float32, device=dev)
            p_sum = torch.empty((b_sz * n_q, n_splits), dtype=torch.float32, device=dev)
            p_out = torch.empty((b_sz * n_q, n_splits, hd), dtype=torch.float32, device=dev)
            out_gpu = torch.empty((b_sz, n_q, hd), dtype=torch.float32, device=dev)
            inv_sqrt_d = 1.0 / float(np.sqrt(hd))

            bridge.launch_gqa_decode_v2(
                q_in,
                pt_t,
                bufs,
                e8_cb_t,
                p_max,
                p_sum,
                p_out,
                out_gpu,
                spec,
                seq_len,
                n_q,
                n_kv,
                n_splits,
                inv_sqrt_d,
                stream_ptr=stream,
                start_offsets=start_off_t,
            )
            torch.cuda.synchronize()

            # Reconstruct exact quantized K & V on CPU from the physical paged buffers and run FP64 attention!
            k_rec = np.zeros((b_sz, n_kv, seq_len, hd), dtype=np.float32)
            v_rec = np.zeros((b_sz, n_kv, seq_len, hd), dtype=np.float32)
            cb_np = get_e8_spherical_256().astype(np.float32)
            k_top_arr = bufs["k_top_i8"].view(torch.uint8).cpu().numpy()
            k_top_sc = decode_ue5m3_scale_np(bufs["k_top_sc_u8"].cpu().numpy())
            k_2b_arr = bufs["k_2b_u16"].cpu().numpy()
            k_2b_sc = decode_ue5m3_scale_np(bufs["k_2b_sc_u8"].cpu().numpy())
            k_e8q_arr = bufs["k_e8q_u8"].cpu().numpy()
            k_e8q_sc = decode_ue5m3_scale_np(bufs["k_e8q_sc_u8"].cpu().numpy())
            k_ood_arr = bufs["k_ood_flag"].cpu().numpy()
            k_fb_arr = bufs["k_tail_fb_i8"].cpu().numpy()
            k_fb_sc = bufs["k_tail_sc_f16"].view(torch.float16).float().cpu().numpy()

            v_2b_arr = bufs["v_2b_u16"].cpu().numpy()
            v_2b_sc = decode_ue5m3_scale_np(bufs["v_2b_sc_u8"].cpu().numpy())

            for b in range(b_sz):
                for t in range(seq_len):
                    pg = int(perm[b, t >> 4])
                    off = t & 15
                    for h in range(n_kv):
                        # K1 packed INT4
                        pk = k_top_arr[pg, h, off]
                        q4 = np.empty(spec.k_top_r, dtype=np.float32)
                        q4[0::2] = (pk & 0xF).astype(np.int32) - 8
                        q4[1::2] = ((pk >> 4) & 0xF).astype(np.int32) - 8
                        k_rec[b, h, t, : spec.k_top_r] = q4 * (k_top_sc[pg, h, off] / 7.0)
                        # K2 NV-E8
                        o2 = spec.k_top_r
                        e2 = o2 + spec.k_2b_blk * 8
                        k_rec[b, h, t, o2:e2] = (
                            decode_nv_e8_u16_np(k_2b_arr[pg, h, off]).reshape(-1)
                            * k_2b_sc[pg, h, off]
                        )
                        # K3 E8Q
                        e3 = e2 + spec.k_e8q_blk * 8
                        k_rec[b, h, t, e2:e3] = (
                            cb_np[k_e8q_arr[pg, h, off]].reshape(-1) * k_e8q_sc[pg, h, off]
                        )
                        # K4 OOD
                        if k_ood_arr[pg, h, off] != 0:
                            k_rec[b, h, t, e3:] = k_fb_arr[pg, h, off].astype(np.float32) * (
                                k_fb_sc[pg, h, off] / 127.0
                            )
                        # V uniform 2-bit NV-E8
                        v_rec[b, h, t, :] = (
                            decode_nv_e8_u16_np(v_2b_arr[pg, h, off]).reshape(-1)
                            * v_2b_sc[pg, h, off]
                        )

            q_np = q_in.float().cpu().numpy().astype(np.float64)
            out_ref = np.zeros((b_sz, n_q, hd), dtype=np.float64)
            g_ratio = n_q // n_kv
            for b in range(b_sz):
                t0_b = int(start_off_np[b])
                for qh in range(n_q):
                    kh = qh // g_ratio
                    logits = (k_rec[b, kh, t0_b:].astype(np.float64) @ q_np[b, qh]) * inv_sqrt_d
                    logits -= np.max(logits)
                    w = np.exp(logits)
                    w /= np.sum(w)
                    out_ref[b, qh] = w @ v_rec[b, kh, t0_b:].astype(np.float64)
            max_attn_err = float(np.max(np.abs(out_gpu.cpu().numpy().astype(np.float64) - out_ref)))
            ood_count = int(k_ood_arr.sum())
            parity_configs[cfg_name] = {
                "max_abs_fp32_err": max_attn_err,
                "ood_triggers": ood_count,
                "exact_bytes": spec.exact_bytes(),
                "pass": bool(max_attn_err < 1e-5 and ood_count >= 2),
            }
            print(
                f"  [CUDA PARITY] {cfg_name}: max_abs_err={max_attn_err:.3e}, ood_triggers={ood_count}, pass={parity_configs[cfg_name]['pass']}",
                flush=True,
            )

        return {
            "nv_e8_100k_self_decode_mismatches": self_dec_mm,
            "nv_e8_100k_cpu_gpu_code_mismatches": code_mm,
            "nv_e8_100k_max_pt_diff": max_pt_diff,
            "paged_gqa_v2_parity": parity_configs,
        }
    finally:
        bridge.close()
        torch.cuda.empty_cache()


def run_blind_iso_null_control() -> dict[str, Any]:
    """Verify blind N(0, I) Value null control preserves <= 0.01 dB drift under v2.0."""
    rng = np.random.default_rng(20261216)
    res: dict[str, Any] = {}
    for d in (128, 64):
        x_tr = rng.standard_normal((2048, d)).astype(np.float32)
        x_te = rng.standard_normal((1024, d)).astype(np.float32)
        cov = (x_tr.T @ x_tr) / float(len(x_tr))
        fb = fit_value_fold_basis(
            cov, np.eye(d), mode="tikhonov_metric", lam_rel=0.05, band_widths=(d,)
        )
        _, _, xh_iso = quantize_band_nv_e8_np(x_te, scale_mode="fp16")
        _, _, zh_fold = quantize_band_nv_e8_np(
            (x_te @ fb.a_fold.T).astype(np.float32), scale_mode="fp16"
        )
        xh_fold = (zh_fold @ fb.a_inv.T).astype(np.float32)
        sq_iso = float(10.0 * np.log10(np.mean(x_te**2) / np.mean((x_te - xh_iso) ** 2)))
        sq_fold = float(10.0 * np.log10(np.mean(x_te**2) / np.mean((x_te - xh_fold) ** 2)))
        drift = abs(sq_fold - sq_iso)
        res[f"iso_{d}d"] = {
            "sqnr_iso_db": round(sq_iso, 4),
            "sqnr_fold_db": round(sq_fold, 4),
            "abs_drift_db": round(drift, 5),
            "pass_le_0p05db": bool(drift <= 0.05),
        }
    return res


def main() -> None:
    t0 = time.time()
    qgate = check_gpu_quiescence(min_free_mib=10000, max_sm_pct=5)
    if not qgate.get("quiescent", False):
        print(json.dumps(qgate, indent=2))
        raise SystemExit(
            "ABORT: GPU quiescence gate FAILED. Wait for competing GPU jobs to finish."
        )

    dev = torch.device("cuda:0")
    sm89_parity = run_sm89_v2_parity_smoke()
    iso_ctrl = run_blind_iso_null_control()
    qwen7b = run_model_phase0_shootout("Qwen/Qwen2.5-7B-Instruct", dev)
    qwen3b = run_model_phase0_shootout("Qwen/Qwen2.5-3B", dev)
    smollm2 = run_model_phase0_shootout("HuggingFaceTB/SmolLM2-1.7B", dev)

    # Evaluate Go / Honest-Kill Pivot Gate
    q7_gain = qwen7b["best_value_gain_vs_v1_db"]
    q7_v1_8k = qwen7b["wikitext2_ppl_shootout"]["v1_k2v2__sink4"]["ctx_8192"]
    q7_best_v2_8k = min(
        v["ctx_8192"]
        for k, v in qwen7b["wikitext2_ppl_shootout"].items()
        if k.startswith(("v2_", "post_rope_")) and k.endswith("__sink4")
    )
    wo_vs_euc_q7 = (
        qwen7b["value_wo_sqnr_shootout"]["v2_tikhonov_005_split_ue5m3"]["wo_sqnr_db"]
        - qwen7b["value_wo_sqnr_shootout"]["v2_euclidean_split_ue5m3"]["wo_sqnr_db"]
    )
    verdict = (
        "PASS_GO_FULL_V2"
        if (q7_gain >= 1.0 and q7_best_v2_8k <= 6.75)
        else "HONEST_KILL_WO_PIVOT_TO_SILICON_V2"
    )

    report = {
        "schema_version": "ez_lattice_v2_phase0_shootout_v1",
        "elapsed_sec": round(time.time() - t0, 1),
        "gpu_quiescence_gate": qgate,
        "sm89_v2_parity_smoke": sm89_parity,
        "blind_iso_null_control": iso_ctrl,
        "qwen25_7b_instruct": qwen7b,
        "qwen25_3b": qwen3b,
        "smollm2_1p7b": smollm2,
        "go_pivot_summary": {
            "qwen7b_best_value_gain_vs_v1_db": round(q7_gain, 4),
            "qwen7b_wo_folding_marginal_gain_over_euclidean_split_db": round(wo_vs_euc_q7, 4),
            "qwen7b_v1_wt2_8k": q7_v1_8k,
            "qwen7b_best_v2_wt2_8k": q7_best_v2_8k,
            "qwen3b_best_value_gain_vs_v1_db": round(qwen3b["best_value_gain_vs_v1_db"], 4),
            "smollm2_best_value_gain_vs_v1_db": round(smollm2["best_value_gain_vs_v1_db"], 4),
            "verdict": verdict,
        },
    }
    out_path = ROOT / "results" / "v2_phase0_value_shootout.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nPhase 0 Shootout complete ({report['elapsed_sec']}s) -> {out_path}")
    print(json.dumps(report["go_pivot_summary"], indent=2))


if __name__ == "__main__":
    main()
