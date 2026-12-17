"""EZ-Lattice v2.0 Phase-0.5 Gate: Exact R_m*mu_k Separation + Whole-Pair RoPE-Invariant Keys.

Verifies on quiescent RTX 4070 Ti SUPER (<= 12 GiB VRAM) that separating exact R_m*mu_k
(0 extra KV bytes) + sorting whole RoPE pairs (j, j + D/2) eliminates the Post-RoPE
PPL=238 / 95.6% OOD failure natively in sm_89 silicon across Qwen-7B, Qwen-3B, and SmolLM2.
Compares pair_tail (60.3 B), pair_fullD (k_tail=0, 64.0 B / 66.0 B), and iso_k control
for both bijective NV-E8 and E8Q x 2 codecs with uniform isotropic FWHT Values + UE5M3.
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
from transformers.cache_utils import DynamicCache

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.cuda_sm89_parity_and_bench import check_gpu_quiescence  # noqa: E402
from bench.suite_b_kv_qwen7b import (  # noqa: E402
    _apply_rope_torch,
    _inv_rope_torch,
    build_decontaminated_calibration_texts,
    quantize_scalar_sym_torch,
)
from bench.v2_phase0_value_shootout import (  # noqa: E402
    _quantize_scale_torch,
    load_wikitext2_tokens,
    quantize_e8q_1b_v2_torch,
    quantize_nv_e8_bijective_torch,
    quantize_top_sym_v2_torch,
)
from src.ez_lattice.lattices import get_e8_spherical_256  # noqa: E402
from src.ez_lattice.planner import orthogonal_band_equalizer  # noqa: E402


def quantize_e8q_x2_ue5m3_torch(
    x: torch.Tensor, cb_e8: torch.Tensor, gamma: float = 0.55, s_mult: float = 1.9
) -> torch.Tensor:
    """2-Stage Residual E8Q (16b/8D = 2.00 bpd) with UE5M3 1-byte scale."""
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
    alpha = _quantize_scale_torch((num / den).clamp_min(0.0), scale_mode="ue5m3")
    return c_comb * alpha


def build_rope_tables(
    model: Any, max_pos: int, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract exact model RoPE cos/sin tables [max_pos, head_dim] in float32."""
    rotary = model.model.rotary_emb
    pos = torch.arange(max_pos, device=dev).unsqueeze(0)
    hd = int(
        getattr(
            model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads
        )
    )
    dummy = torch.zeros((1, max_pos, hd), dtype=torch.float32, device=dev)
    with torch.no_grad():
        cos, sin = rotary(dummy, pos)
    cos_t: torch.Tensor = cos[0].float().to(dev)
    sin_t: torch.Tensor = sin[0].float().to(dev)
    return cos_t, sin_t


def calibrate_rope_pair_stats(
    model: Any,
    cal_seqs: list[torch.Tensor],
    cos_tab: torch.Tensor,
    sin_tab: torch.Tensor,
    dev: torch.device,
) -> dict[str, Any]:
    """Calibrate Pre-RoPE mean mu_k_pre and phase-averaged RoPE-pair energies (K and Q*K)."""
    n_l = int(model.config.num_hidden_layers)
    n_q = int(model.config.num_attention_heads)
    n_kv = int(model.config.num_key_value_heads)
    hd = int(getattr(model.config, "head_dim", model.config.hidden_size // n_q))
    gqa = n_q // n_kv
    half = hd // 2
    emb_dev = next(model.model.embed_tokens.parameters()).device

    # Hook q_proj to measure RoPE-invariant Query pair energy E[q_j^2 + q_{j+half}^2] per KV group
    q_pair_sum = np.zeros((n_l, n_kv, half), dtype=np.float64)
    q_tok_cnt = [0] * n_l
    hooks = []

    def _make_q_hook(li: int) -> Any:
        def _hook(_mod: Any, _inp: Any, out: torch.Tensor) -> None:
            # out: (1, S, n_q * hd)
            q_body = out[0, 4:].detach().float().view(-1, n_kv, gqa, hd)
            qa = q_body[..., :half]
            qb = q_body[..., half:]
            pe = (qa * qa + qb * qb).mean(dim=2).sum(dim=0).cpu().numpy()  # (n_kv, half)
            q_pair_sum[li] += pe
            q_tok_cnt[li] += int(q_body.shape[0])

        return _hook

    hooks = [
        model.model.layers[li].self_attn.q_proj.register_forward_hook(_make_q_hook(li))
        for li in range(n_l)
    ]

    # Pass 1: Pre-RoPE mean mu_k_pre + Q pair energy
    k_pre_sum = np.zeros((n_l, n_kv, hd), dtype=np.float64)
    n_tok = 0
    cos_c = cos_tab[4:256][None, None, :, :]
    sin_c = sin_tab[4:256][None, None, :, :]
    try:
        with torch.no_grad():
            for seq in cal_seqs[:24]:
                out = model(input_ids=seq[:, :256].to(emb_dev), use_cache=True, logits_to_keep=1)
                pkv = out.past_key_values
                for li in range(n_l):
                    kt = (
                        pkv.layers[li].keys[:, :, 4:].to(dev).float()
                        if hasattr(pkv, "layers")
                        else pkv[li][0][:, :, 4:].to(dev).float()
                    )
                    k_pre = _inv_rope_torch(kt, cos_c, sin_c)[0]  # (Hkv, 252, D)
                    k_pre_sum[li] += k_pre.sum(dim=1).cpu().numpy()
                n_tok += 252
                del out, pkv
    finally:
        for h in hooks:
            h.remove()

    mu_k_pre = (k_pre_sum / float(n_tok)).astype(np.float32)  # (n_l, n_kv, hd)
    q_pair_var = np.zeros((n_l, n_kv, half), dtype=np.float64)
    for li in range(n_l):
        q_pair_var[li] = 0.5 * q_pair_sum[li] / max(1, q_tok_cnt[li])

    # Pass 2: Zero-mean RoPE-pair variance & exact tail-norm distribution (invariant under R_m!)
    k_pair_sum = np.zeros((n_l, n_kv, half), dtype=np.float64)
    mu_t = [torch.from_numpy(mu_k_pre[li]).to(dev) for li in range(n_l)]
    with torch.no_grad():
        for seq in cal_seqs[:24]:
            out = model(input_ids=seq[:, :256].to(emb_dev), use_cache=True, logits_to_keep=1)
            pkv = out.past_key_values
            for li in range(n_l):
                kt = (
                    pkv.layers[li].keys[:, :, 4:].to(dev).float()
                    if hasattr(pkv, "layers")
                    else pkv[li][0][:, :, 4:].to(dev).float()
                )
                r_pre = _inv_rope_torch(kt, cos_c, sin_c)[0] - mu_t[li][:, None, :]
                ra = r_pre[..., :half]
                rb = r_pre[..., half:]
                k_pair_sum[li] += (ra * ra + rb * rb).sum(dim=1).cpu().numpy()
            del out, pkv

    k_pair_var = 0.5 * k_pair_sum / float(n_tok)  # exact asymptotic Post-RoPE pair variance!
    qk_pair_score = np.sqrt(np.maximum(q_pair_var, 1e-12) * np.maximum(k_pair_var, 1e-12))

    # Build whole-pair permutation indices: pair p -> dims (p, p + half)
    def _build_perm(score_arr: np.ndarray) -> list[torch.Tensor]:
        perms = []
        for li in range(n_l):
            p_h = []
            for hi in range(n_kv):
                order = np.argsort(score_arr[li, hi])[::-1]
                idx = np.empty(hd, dtype=np.int64)
                idx[0::2] = order
                idx[1::2] = order + half
                p_h.append(torch.from_numpy(idx))
            perms.append(torch.stack(p_h, dim=0).to(dev))  # (Hkv, D)
        return perms

    perm_k = _build_perm(k_pair_var)
    perm_qk = _build_perm(qk_pair_score)

    # Calibrate 99.5th-pct tail norm (for tail = last 16 pairs on D=128 or last 8 pairs on D=64)
    k_act = 96 if hd == 128 else 48
    tau_k: list[torch.Tensor] = []
    tau_qk: list[torch.Tensor] = []
    buf_k: list[list[list[float]]] = [[[] for _ in range(n_kv)] for _ in range(n_l)]
    buf_qk: list[list[list[float]]] = [[[] for _ in range(n_kv)] for _ in range(n_l)]
    with torch.no_grad():
        for seq in cal_seqs[:16]:
            out = model(input_ids=seq[:, :256].to(emb_dev), use_cache=True, logits_to_keep=1)
            pkv = out.past_key_values
            for li in range(n_l):
                kt = (
                    pkv.layers[li].keys[:, :, 4:].to(dev).float()
                    if hasattr(pkv, "layers")
                    else pkv[li][0][:, :, 4:].to(dev).float()
                )
                r_post = kt - _apply_rope_torch(mu_t[li][None, :, None, :], cos_c, sin_c)
                # Gather tail dims per head
                for hi in range(n_kv):
                    tk = r_post[0, hi][:, perm_k[li][hi, k_act:]]
                    tqk = r_post[0, hi][:, perm_qk[li][hi, k_act:]]
                    buf_k[li][hi].extend(torch.linalg.norm(tk, dim=-1).cpu().tolist())
                    buf_qk[li][hi].extend(torch.linalg.norm(tqk, dim=-1).cpu().tolist())
            del out, pkv
    for li in range(n_l):
        tau_k.append(
            torch.tensor(
                [float(np.percentile(buf_k[li][hi], 99.5)) for hi in range(n_kv)], device=dev
            )
        )
        tau_qk.append(
            torch.tensor(
                [float(np.percentile(buf_qk[li][hi], 99.5)) for hi in range(n_kv)], device=dev
            )
        )

    return {
        "mu_k_pre": mu_t,
        "perm_k": perm_k,
        "perm_qk": perm_qk,
        "tau_k": tau_k,
        "tau_qk": tau_qk,
        "k_pair_var_aniso_ratio": round(
            float(np.median(k_pair_var.max(axis=-1) / np.maximum(k_pair_var.min(axis=-1), 1e-12))),
            2,
        ),
        "qk_pair_score_aniso_ratio": round(
            float(
                np.median(
                    qk_pair_score.max(axis=-1) / np.maximum(qk_pair_score.min(axis=-1), 1e-12)
                )
            ),
            2,
        ),
    }


def eval_model_phase05(model_name: str, dev: torch.device) -> dict[str, Any]:
    print(f"\n================ PHASE-0.5 ROPE-PAIR GATE: {model_name} ================", flush=True)
    tok: Any = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model: Any = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="auto" if "7B" in model_name else "cuda:0",
        max_memory={0: "9600MiB", "cpu": "48GiB"} if "7B" in model_name else None,
        attn_implementation="sdpa",
        local_files_only=True,
        use_kernels=False,
    )
    model.eval()
    emb_dev = next(model.model.embed_tokens.parameters()).device
    hd = int(
        getattr(
            model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads
        )
    )
    cb_e8 = torch.from_numpy(get_e8_spherical_256().astype(np.float32)).to(dev)
    h_eq = {
        w: torch.from_numpy(orthogonal_band_equalizer(w).astype(np.float32)).to(dev)
        for w in (16, 24, 32, 48, 64, 128)
    }

    wt_ids, holdout_texts = load_wikitext2_tokens(tok, max_tokens=8192)
    cal_seqs, decontam = build_decontaminated_calibration_texts(
        tok, holdout_texts, n_seqs=32, seq_len=512
    )
    cos_tab, sin_tab = build_rope_tables(model, 8256, dev)
    stats = calibrate_rope_pair_stats(model, cal_seqs, cos_tab, sin_tab, dev)
    print(
        f"  RoPE-pair anisotropy median max/min: K={stats['k_pair_var_aniso_ratio']}x, QK={stats['qk_pair_score_aniso_ratio']}x",
        flush=True,
    )

    # Candidate definitions: (name, sort_mode, k_bands=(top, b2, b1, tail), codec, sink_keep)
    if hd == 128:
        candidates = [
            ("pair_k_tail32_nve8__sink0", "k", (16, 48, 32, 32), "nve8", 0),
            ("pair_k_tail32_nve8__sink4", "k", (16, 48, 32, 32), "nve8", 4),
            ("pair_qk_tail32_nve8__sink0", "qk", (16, 48, 32, 32), "nve8", 0),
            ("pair_qk_tail32_nve8__sink4", "qk", (16, 48, 32, 32), "nve8", 4),
            ("pair_qk_fullD_64B_nve8__sink0", "qk", (16, 48, 64, 0), "nve8", 0),
            ("pair_qk_fullD_64B_nve8__sink4", "qk", (16, 48, 64, 0), "nve8", 4),
            ("pair_qk_fullD_66B_nve8__sink0", "qk", (16, 64, 48, 0), "nve8", 0),
            ("iso_k_rmmu_nve8__sink0", "iso", (0, 128, 0, 0), "nve8", 0),
            ("iso_k_rmmu_nve8__sink4", "iso", (0, 128, 0, 0), "nve8", 4),
            ("pair_qk_tail32_e8qx2__sink4", "qk", (16, 48, 32, 32), "e8qx2", 4),
            ("pair_qk_fullD_64B_e8qx2__sink0", "qk", (16, 48, 64, 0), "e8qx2", 0),
            ("pair_qk_fullD_64B_e8qx2__sink4", "qk", (16, 48, 64, 0), "e8qx2", 4),
        ]
    else:
        candidates = [
            ("pair_k_tail16_nve8__sink0", "k", (8, 24, 16, 16), "nve8", 0),
            ("pair_k_tail16_nve8__sink4", "k", (8, 24, 16, 16), "nve8", 4),
            ("pair_qk_tail16_nve8__sink0", "qk", (8, 24, 16, 16), "nve8", 0),
            ("pair_qk_tail16_nve8__sink4", "qk", (8, 24, 16, 16), "nve8", 4),
            ("pair_qk_fullD_34B_nve8__sink0", "qk", (8, 24, 32, 0), "nve8", 0),
            ("pair_qk_fullD_34B_nve8__sink4", "qk", (8, 24, 32, 0), "nve8", 4),
            ("iso_k_rmmu_nve8__sink0", "iso", (0, 64, 0, 0), "nve8", 0),
            ("iso_k_rmmu_nve8__sink4", "iso", (0, 64, 0, 0), "nve8", 4),
            ("pair_qk_tail16_e8qx2__sink4", "qk", (8, 24, 16, 16), "e8qx2", 4),
            ("pair_qk_fullD_34B_e8qx2__sink0", "qk", (8, 24, 32, 0), "e8qx2", 0),
            ("pair_qk_fullD_34B_e8qx2__sink4", "qk", (8, 24, 32, 0), "e8qx2", 4),
        ]

    class _RoPEPairCache(DynamicCache):
        def __init__(
            self,
            sort_mode: str,
            k_bands: tuple[int, int, int, int],
            codec: str,
            sink_keep: int,
            cos_t: torch.Tensor,
            sin_t: torch.Tensor,
            cal_stats: dict[str, Any],
        ) -> None:
            super().__init__()
            self.sort_mode = sort_mode
            self.k_bands = k_bands
            self.codec = codec
            self.sink_keep = sink_keep
            self.cos_t = cos_t
            self.sin_t = sin_t
            self.cal_stats = cal_stats
            self.ood_rates: list[float] = []

        def _q2(self, x: torch.Tensor) -> torch.Tensor:
            if self.codec == "nve8":
                return quantize_nv_e8_bijective_torch(x, "ue5m3")
            return quantize_e8q_x2_ue5m3_torch(x, cb_e8)

        def update(
            self,
            key_states: torch.Tensor,
            value_states: torch.Tensor,
            layer_idx: int,
            *args: Any,
            **kw: Any,
        ) -> tuple[torch.Tensor, torch.Tensor]:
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
            cos_m = self.cos_t[p0:p1][None, None, :, :]
            sin_m = self.sin_t[p0:p1][None, None, :, :]
            mu_pre = self.cal_stats["mu_k_pre"][layer_idx][None, :, None, :]
            rm_mu = _apply_rope_torch(mu_pre, cos_m, sin_m)
            r_post = k_body - rm_mu  # (1, Hkv, S, D)

            r_top, r_b2, r_b1, r_tail = self.k_bands
            if self.sort_mode == "iso":
                hd_mat = h_eq[hd]
                r_hat = self._q2(r_post @ hd_mat.T) @ hd_mat
                k_hat = r_hat + rm_mu
            else:
                perm = (
                    self.cal_stats["perm_k"][layer_idx]
                    if self.sort_mode == "k"
                    else self.cal_stats["perm_qk"][layer_idx]
                )
                # Gather whole-pair sorted coordinates: perm is (Hkv, D)
                idx = perm[None, :, None, :].expand(r_post.shape[0], -1, r_post.shape[2], -1)
                zp = torch.gather(r_post, -1, idx)
                zp_hat = torch.zeros_like(zp)
                off = 0
                if r_top > 0:
                    zp_hat[..., off : off + r_top] = quantize_top_sym_v2_torch(
                        zp[..., off : off + r_top], 4, "ue5m3"
                    )
                    off += r_top
                if r_b2 > 0:
                    hb = h_eq[r_b2]
                    zp_hat[..., off : off + r_b2] = self._q2(zp[..., off : off + r_b2] @ hb.T) @ hb
                    off += r_b2
                if r_b1 > 0:
                    hb = h_eq[r_b1]
                    zp_hat[..., off : off + r_b1] = (
                        quantize_e8q_1b_v2_torch(zp[..., off : off + r_b1] @ hb.T, cb_e8, "ue5m3")
                        @ hb
                    )
                    off += r_b1
                if r_tail > 0:
                    tail = zp[..., off:]
                    tau = (
                        self.cal_stats["tau_k"][layer_idx]
                        if self.sort_mode == "k"
                        else self.cal_stats["tau_qk"][layer_idx]
                    )
                    ood_mask = torch.linalg.norm(tail, dim=-1) > tau[None, :, None]
                    self.ood_rates.append(float(ood_mask.float().mean().item()))
                    if ood_mask.any():
                        fb = quantize_scalar_sym_torch(tail, bits=8)
                        zp_hat[..., off:] = torch.where(
                            ood_mask.unsqueeze(-1), fb, zp_hat[..., off:]
                        )
                r_hat = torch.empty_like(r_post)
                r_hat.scatter_(-1, idx, zp_hat)
                k_hat = r_hat + rm_mu

            # Uniform isotropic Hadamard Value (exact fused FWHT equivalent!)
            hv = h_eq[hd]
            v_hat = self._q2(v_body @ hv.T) @ hv

            if sink_now > 0:
                k_out = torch.cat(
                    [key_states[:, :, :sink_now, :], k_hat.to(device=orig_dev, dtype=dt)], dim=2
                )
                v_out = torch.cat(
                    [value_states[:, :, :sink_now, :], v_hat.to(device=orig_dev, dtype=dt)], dim=2
                )
            else:
                k_out = k_hat.to(device=orig_dev, dtype=dt)
                v_out = v_hat.to(device=orig_dev, dtype=dt)
            return super().update(k_out, v_out, layer_idx, *args, **kw)

    results: dict[str, Any] = {}
    for cname, smode, k_bands, codec, sk in candidates:
        row: dict[str, float] = {}
        r_top, r_b2, r_b1, r_tail = k_bands
        k_bytes = (
            (r_top / 2.0 + (1.0 if r_top > 0 else 0.0))
            + (r_b2 / 4.0 + (1.0 if r_b2 > 0 else 0.0))
            + (r_b1 / 8.0 + (1.0 if r_b1 > 0 else 0.0))
            + (1.0 + 0.005 * (r_tail + 2.0) if r_tail > 0 else 0.0)
        )
        v_bytes = hd / 4.0 + 1.0
        row["total_bytes_per_tok_head"] = round(k_bytes + v_bytes, 3)

        for cl in (512, 2048, 8192):
            ids = wt_ids[:, :cl]
            cache = _RoPEPairCache(smode, k_bands, codec, sk, cos_tab, sin_tab, stats)
            nll = 0.0
            ntok = 0
            chunk = 256
            with torch.no_grad():
                for pos in range(0, cl - 1, chunk):
                    end = min(pos + chunk, cl - 1)
                    inp = ids[:, pos:end].to(emb_dev)
                    tgt = ids[:, pos + 1 : end + 1].to(emb_dev)
                    out = model(input_ids=inp, past_key_values=cache, use_cache=True)
                    logits = out.logits.float()
                    nll += float(
                        torch.nn.functional.cross_entropy(
                            logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum"
                        ).item()
                    )
                    ntok += int(tgt.numel())
                    del out, logits
            row[f"ctx_{cl}"] = round(float(np.exp(nll / max(ntok, 1))), 4)
            if cl == 8192:
                row["ood_rate_8k"] = round(
                    float(np.mean(cache.ood_rates)) if cache.ood_rates else 0.0, 5
                )
            del cache
            torch.cuda.empty_cache()
        results[cname] = row
        print(
            f"  {cname:34s} ({row['total_bytes_per_tok_head']:5.2f} B): "
            f"512={row['ctx_512']:6.4f}  2K={row['ctx_2048']:6.4f}  8K={row['ctx_8192']:6.4f}  ood={row['ood_rate_8k']:.4f}",
            flush=True,
        )

    peak_mib = float(torch.cuda.max_memory_allocated() / (1024.0**2))
    del model, stats, cos_tab, sin_tab
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return {
        "model": model_name,
        "head_dim": hd,
        "decontamination_overlaps": decontam,
        "peak_vram_allocated_mib": round(peak_mib, 1),
        "candidates": results,
    }


def main() -> None:
    t0 = time.time()
    qgate = check_gpu_quiescence(min_free_mib=10000, max_sm_pct=5)
    if not qgate.get("quiescent", False):
        print(json.dumps(qgate, indent=2))
        raise SystemExit("ABORT: GPU quiescence gate FAILED.")
    dev = torch.device("cuda:0")
    report = {
        "schema_version": "ez_lattice_v2_phase05_rope_pair_gate_v1",
        "gpu_quiescence_gate": qgate,
        "qwen25_7b_instruct": eval_model_phase05("Qwen/Qwen2.5-7B-Instruct", dev),
        "qwen25_3b": eval_model_phase05("Qwen/Qwen2.5-3B", dev),
        "smollm2_1p7b": eval_model_phase05("HuggingFaceTB/SmolLM2-1.7B", dev),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = ROOT / "results" / "v2_phase05_rope_pair_gate.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nPHASE-0.5 ROPE-PAIR GATE COMPLETE ({report['elapsed_sec']}s) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
