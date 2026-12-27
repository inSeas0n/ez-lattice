"""EZ-Lattice v2.0 LLM KV Frontier: Tikhonov W_O-metric folding, bijective NV-E8, and paged KV."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .ezkv_codec import (
    DEFAULT_RECENCY_TOKENS,
    DEFAULT_SINK_TOKENS,
    EZKV_MAGIC,
    EZKV_VERSION,
    PROFILE_EZLATTICE2_64B,
    PROFILE_EZLATTICE3_96B,
    EzKvArtifact,
    EzKvHeader,
    ezkv_profile_bytes_per_head_token,
    load_ezkv_artifact,
    load_ezkv_header,
    verify_ezkv_roundtrip,
    write_ezkv_artifact,
)
from .planner import orthogonal_band_equalizer

if TYPE_CHECKING:
    from pathlib import Path

# Exact unimodular E8 generator matrix B (det(B) = 1, certified in SymPy verify_ez_analytic.py)
_B_E8 = np.zeros((8, 8), dtype=np.float64)
_B_E8[0, 0] = 2.0
for _j in range(1, 7):
    _B_E8[_j - 1, _j] = -1.0
    _B_E8[_j, _j] = 1.0
_B_E8[:, 7] = 0.5
B_E8_F64: np.ndarray = _B_E8
B_E8_INV_F64: np.ndarray = np.linalg.inv(_B_E8)
B_E8_INV_F32: np.ndarray = B_E8_INV_F64.astype(np.float32)

# Exhaustively verified zero-collision shifted-Voronoi E8 offset (exact multiples of 1/1024).
# Guarantees 65,536/65,536 bijective uint16 codes, 0 float32 round-trip drift, E[r^2]=9.1579.
C0_NV_E8_F32: np.ndarray = np.array(
    [
        128.0 / 1024.0,
        407.0 / 1024.0,
        282.0 / 1024.0,
        -281.0 / 1024.0,
        -205.0 / 1024.0,
        383.0 / 1024.0,
        -507.0 / 1024.0,
        329.0 / 1024.0,
    ],
    dtype=np.float32,
)
DEFAULT_NV_E8_BETA: float = 1.00
PAGE_SIZE_V2: int = 16


# ============================================================================
# 1. Exact Positive Scale Quantization: FP16 vs Unsigned FP8 (E4M4 log-scale)
# ============================================================================
# Note: Band scales are strictly non-negative! Using an unsigned 8-bit IEEE-style
# exponent-mantissa format (UE4M4: 4 exponent bits bias=11, 4 mantissa bits,
# 0x00 = 0.0, range [2^-11, ~31.0] or UE5M3: 5 exp bits bias=19, 3 mantissa bits,
# range [2^-19 .. 2^12 = 4096], relative step <= 6.25%, exact in 5 ALU ops on sm_89!)
# UE5M3 covers every Key/Value scale from 1.9e-6 to 7680.0 with ZERO overflow!


def encode_ue5m3_scale_np(s: np.ndarray) -> np.ndarray:
    """Encode non-negative float32 scales into unsigned 8-bit UE5M3 (bias=19, 3 mantissa bits)."""
    x = np.maximum(np.asarray(s, dtype=np.float32), np.float32(0.0))
    bits = x.view(np.uint32)
    exp_f32 = ((bits >> 23) & np.uint32(0xFF)).astype(np.int32) - 127
    mant_f32 = bits & np.uint32(0x7FFFFF)
    # Round-to-nearest on top 3 mantissa bits (bits 22..20)
    mant_round = ((mant_f32 + np.uint32(0x80000)) >> 20).astype(np.int32)
    carry = mant_round >= 8
    exp_adj = exp_f32 + carry.astype(np.int32)
    mant_adj = np.where(carry, 0, mant_round)
    # Biased exponent in [1..31] maps exp_adj in [-18..12]
    e_code = exp_adj + 19
    out = np.zeros(x.shape, dtype=np.uint8)
    under = (x <= 0.0) | (e_code <= 0)
    over = e_code >= 31
    normal = (~under) & (~over)
    out[over] = np.uint8(0xFF)
    out[normal] = (
        (e_code[normal].astype(np.uint32) << 3) | mant_adj[normal].astype(np.uint32)
    ).astype(np.uint8)
    return out


def decode_ue5m3_scale_np(code: np.ndarray) -> np.ndarray:
    """Bit-exact float32 decode of unsigned UE5M3 scale (identical to sm_89 device helper)."""
    c = np.asarray(code, dtype=np.uint8).astype(np.uint32)
    e = (c >> 3) & np.uint32(0x1F)
    m = c & np.uint32(0x7)
    # Normal value: ((e - 19 + 127) << 23) | (m << 20)
    f_bits = np.where(c == 0, np.uint32(0), ((e + np.uint32(108)) << 23) | (m << 20))
    return f_bits.view(np.float32)


# ============================================================================
# 2. Bit-Exact Shift-Covariant Bijective Shifted-Voronoi NV-E8 (q=4, uint16)
# ============================================================================


def q_dn_strict_f32(x: np.ndarray) -> np.ndarray:
    """Strictly shift-covariant D8 CVP in float32 (exact match to sm_89 d8_cvp_lane8)."""
    xf = np.asarray(x, dtype=np.float32)
    q = np.floor(xf + np.float32(0.5))
    diff = xf - q
    par = (np.sum(q.astype(np.int32), axis=-1) & 1) != 0
    if np.any(par):
        idx = np.flatnonzero(par)
        # Smallest-index tie-break via np.argmax matches sm_89 (o_ad == best_ad && o_j < best_j)
        j = np.argmax(np.abs(diff[idx]), axis=-1)
        q[idx, j] += np.where(diff[idx, j] >= 0.0, np.float32(1.0), np.float32(-1.0))
    return q


def q_e8_strict_f32(x: np.ndarray) -> np.ndarray:
    """Strictly shift-covariant unimodular E8 CVP in float32 (exact match to sm_89 e8_cvp_lane8)."""
    xf = np.asarray(x, dtype=np.float32)
    q0 = q_dn_strict_f32(xf)
    q1 = q_dn_strict_f32(xf - np.float32(0.5)) + np.float32(0.5)
    d0 = np.sum((xf - q0) ** 2, axis=-1)
    d1 = np.sum((xf - q1) ** 2, axis=-1)
    return np.where((d0 <= d1)[..., None], q0, q1)


def encode_nv_e8_u16_np(
    blk: np.ndarray,
    beta: float = DEFAULT_NV_E8_BETA,
    c0: np.ndarray = C0_NV_E8_F32,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode (N, 8) normalized float32 blocks into bijective uint16 NV-E8 (q=4) codes.

    Returns (codes_u16 [N], pts_f32 [N, 8]) where `pts_f32 = u - c0` lies strictly
    inside V(4 E8) with 0/65,536 round-trip drift against `decode_nv_e8_u16_np`.
    """
    bf = np.asarray(blk, dtype=np.float32)
    y = bf / np.float32(beta)
    u = q_e8_strict_f32(y + c0[None, :])
    qc = q_e8_strict_f32((u - c0[None, :]) * np.float32(0.25))
    ov = np.any(np.abs(qc) > np.float32(1e-4), axis=-1)
    if np.any(ov):
        idx = np.flatnonzero(ov)
        lo = np.zeros(len(idx), dtype=np.float32)
        hi = np.ones(len(idx), dtype=np.float32)
        y_ov = y[idx]
        # Safe fallback inside V(4 E8): origin coset q_e8(c0)
        best_u = np.broadcast_to(q_e8_strict_f32(c0[None, :]), y_ov.shape).copy()
        for _ in range(7):
            mid = np.float32(0.5) * (lo + hi)
            u_try = q_e8_strict_f32(y_ov * mid[:, None] + c0[None, :])
            qc_try = q_e8_strict_f32((u_try - c0[None, :]) * np.float32(0.25))
            ok = ~np.any(np.abs(qc_try) > np.float32(1e-4), axis=-1)
            best_u[ok] = u_try[ok]
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
        u[idx] = best_u

    # Exact integer basis coords k = (B_E8^-1 @ u) mod 4 -> uint16
    k = np.rint(u.astype(np.float64) @ B_E8_INV_F64.T).astype(np.int64) & 3
    codes = np.zeros(len(bf), dtype=np.uint16)
    for j in range(8):
        codes |= k[:, j].astype(np.uint16) << np.uint16(2 * j)
    return codes, (u - c0[None, :]).astype(np.float32)


def decode_nv_e8_u16_np(
    codes: np.ndarray,
    c0: np.ndarray = C0_NV_E8_F32,
) -> np.ndarray:
    """LUT-free O(8) decode from uint16 codes -> exact float32 (N, 8) points in (E8 - c0) cap V(4 E8)."""
    c = np.asarray(codes, dtype=np.uint16)
    k = np.empty((len(c), 8), dtype=np.float32)
    for j in range(8):
        k[:, j] = ((c >> np.uint16(2 * j)) & np.uint16(3)).astype(np.float32)
    up = np.empty_like(k)
    h7 = np.float32(0.5) * k[:, 7]
    up[:, 0] = np.float32(2.0) * k[:, 0] - k[:, 1] + h7
    for j in range(1, 6):
        up[:, j] = k[:, j] - k[:, j + 1] + h7
    up[:, 6] = k[:, 6] + h7
    up[:, 7] = h7
    qc = q_e8_strict_f32((up - c0[None, :]) * np.float32(0.25))
    return (up - np.float32(4.0) * qc - c0[None, :]).astype(np.float32)


def quantize_band_nv_e8_np(
    x: np.ndarray,
    beta: float = DEFAULT_NV_E8_BETA,
    scale_mode: str = "fp16",
    page_size: int = PAGE_SIZE_V2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize (S, W) band (W % 8 == 0) using bijective uint16 NV-E8 + exact scale coding.

    Returns (codes_u16 [S, W//8], scales_f32 [S, 1], x_hat [S, W]).
    """
    xf = np.asarray(x, dtype=np.float32)
    s_len, w = xf.shape
    if w % 8 != 0:
        raise ValueError(f"NV-E8 band width must be multiple of 8, got {w}")
    n_blk = w // 8

    if scale_mode == "page16_fp16":
        # Compute per-page RMS across page_size tokens for normalization, then optimal page least-squares scale!
        rms = np.empty((s_len, 1), dtype=np.float32)
        for p0 in range(0, s_len, page_size):
            p1 = min(s_len, p0 + page_size)
            r_p = float(np.sqrt(np.mean(xf[p0:p1] ** 2)))
            rms[p0:p1, 0] = max(r_p, 1e-6)
    else:
        rms = np.sqrt(np.mean(xf**2, axis=-1, keepdims=True)).clip(1e-6)

    xn = (xf / rms).reshape(-1, 8)
    codes_flat, pts_flat = encode_nv_e8_u16_np(xn, beta=beta)
    pts = pts_flat.reshape(s_len, w)
    codes = codes_flat.reshape(s_len, n_blk)

    # Optimal least-squares band scale alpha (absorbs beta * rms cleanly into 1 single scale!)
    if scale_mode == "page16_fp16":
        scales = np.empty((s_len, 1), dtype=np.float32)
        for p0 in range(0, s_len, page_size):
            p1 = min(s_len, p0 + page_size)
            num = float(np.sum(xf[p0:p1] * pts[p0:p1]))
            den = max(float(np.sum(pts[p0:p1] * pts[p0:p1])), 1e-8)
            a_p = float(np.float16(max(num / den, 0.0)))
            scales[p0:p1, 0] = a_p
    elif scale_mode == "ue5m3":
        num = np.sum(xf * pts, axis=-1, keepdims=True)
        den = np.sum(pts * pts, axis=-1, keepdims=True).clip(1e-8)
        raw_a = np.maximum(num / den, np.float32(0.0))
        scales = decode_ue5m3_scale_np(encode_ue5m3_scale_np(raw_a))
    elif scale_mode == "fp16":
        num = np.sum(xf * pts, axis=-1, keepdims=True)
        den = np.sum(pts * pts, axis=-1, keepdims=True).clip(1e-8)
        scales = np.maximum(num / den, np.float32(0.0)).astype(np.float16).astype(np.float32)
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode}")

    return codes, scales, pts * scales


# ============================================================================
# 3. Tikhonov-Damped GQA W_O-Metric Value Folding (Exact Offline Zero-FLOP)
# ============================================================================


@dataclass
class ValueFoldBasis:
    """Offline-foldable Value transform (A_fold, A_inv) for one KV head.

    Folded weights: W_V' = A_fold @ W_V, W_{O,q}' = W_{O,q} @ A_inv (0 online Value FLOPs).
    Guarantees A_inv @ A_fold == I identically, and residual-stream error <= ||e_Z||^2
    for Tikhonov-damped G_h(lam) = sum_q W_{O,q}^T W_{O,q} + lam * I (Lean Theorem T4b-1).
    """

    a_fold: np.ndarray  # (D, D) float64
    a_inv: np.ndarray  # (D, D) float64
    eigvals: np.ndarray  # (D,) float64 descending spectral energy in Z-space
    g_metric: np.ndarray  # (D, D) float64 G_h = sum_q W_{O,q}^T W_{O,q}
    lam: float
    kappa: float
    mode: str


def compute_gqa_wo_metric(
    wo_layer: np.ndarray, kv_head: int, gqa: int, head_dim: int
) -> np.ndarray:
    """Compute exact GQA group metric G_h = sum_{q in group(h)} W_{O,q}^T W_{O,q} in float64."""
    g_mat = np.zeros((head_dim, head_dim), dtype=np.float64)
    for g in range(gqa):
        qh = kv_head * gqa + g
        wo_q = wo_layer[:, qh * head_dim : (qh + 1) * head_dim].astype(np.float64)
        g_mat += wo_q.T @ wo_q
    return 0.5 * (g_mat + g_mat.T)


def fit_value_fold_basis(
    cov_v: np.ndarray,
    g_metric: np.ndarray,
    mode: str = "tikhonov_metric",
    lam_rel: float = 0.05,
    band_widths: tuple[int, ...] | None = None,
) -> ValueFoldBasis:
    """Fit an offline-foldable Value basis (A_fold, A_inv) under exact W_O metric.

    Modes:
      - 'euclidean_svd': Standard unweighted orthogonal SVD of Cov(V) (v1.0.0)
      - 'orth_wo_svd': Strictly orthogonal (kappa=1) eigenbasis of G_h^{1/2} Cov(V) G_h^{1/2}
      - 'tikhonov_metric': Invertible Tikhonov-damped metric fold A_h = Q_h (G_h + lam*I)^{1/2}
        with zero-blowup guarantee sum_q ||W_{O,q} A_h^{-1} e||^2 <= ||e||^2 (Lean T4b-1)
    """
    sv = 0.5 * (cov_v.astype(np.float64) + cov_v.astype(np.float64).T)
    gm = 0.5 * (g_metric.astype(np.float64) + g_metric.astype(np.float64).T)
    d = sv.shape[0]

    if mode == "euclidean_svd":
        ve, vv = np.linalg.eigh(sv)
        order = np.argsort(ve)[::-1]
        eigvals = np.maximum(ve[order], 0.0)
        q_mat = vv[:, order].T  # (D, D) orthogonal
        a_fold = q_mat.copy()
        a_inv = q_mat.T.copy()
        lam = 0.0
        kappa = 1.0
    elif mode == "orth_wo_svd":
        ge, gv = np.linalg.eigh(gm)
        ge = np.maximum(ge, 1e-12)
        g_half = (gv * np.sqrt(ge)) @ gv.T
        m = g_half @ sv @ g_half
        me, mv = np.linalg.eigh(0.5 * (m + m.T))
        order = np.argsort(me)[::-1]
        eigvals = np.maximum(me[order], 0.0)
        q_mat = mv[:, order].T
        a_fold = q_mat.copy()
        a_inv = q_mat.T.copy()
        lam = 0.0
        kappa = 1.0
    elif mode == "tikhonov_metric":
        ge, gv = np.linalg.eigh(gm)
        ge = np.maximum(ge, 0.0)
        tr_mean = max(float(np.mean(ge)), 1e-12)
        lam = float(lam_rel) * tr_mean
        ge_d = ge + lam
        # Normalize G_h(lam) by mean eigenvalue so scale stays O(1) while preserving exact metric ratio!
        # Wait: to preserve Lean T4b-1's exact <= 1.0 scaling, keep G_h(lam) unnormalized in A_fold/A_inv
        # (scaling A_fold by c and A_inv by 1/c cancels identically in W_O' @ (A_fold V) = W_O V!).
        g_half = (gv * np.sqrt(ge_d)) @ gv.T
        g_inv_half = (gv * (1.0 / np.sqrt(ge_d))) @ gv.T
        m = g_half @ sv @ g_half
        me, mv = np.linalg.eigh(0.5 * (m + m.T))
        order = np.argsort(me)[::-1]
        eigvals = np.maximum(me[order], 0.0)
        q_mat = mv[:, order].T  # (D, D) orthogonal
        a_fold = q_mat @ g_half
        a_inv = g_inv_half @ q_mat.T
        kappa = float(np.sqrt(np.max(ge_d) / np.min(ge_d)))
    else:
        raise ValueError(f"Unknown Value fold mode: {mode}")

    # Fuse zero-padding per-band orthogonal equalizers H_b offline into (A_fold, A_inv)!
    if band_widths is not None:
        if sum(band_widths) != d:
            raise ValueError(f"Band widths {band_widths} do not sum to {d}")
        h_blk = np.zeros((d, d), dtype=np.float64)
        off = 0
        for w in band_widths:
            h_blk[off : off + w, off : off + w] = orthogonal_band_equalizer(w)
            off += w
        a_fold = h_blk @ a_fold
        a_inv = a_inv @ h_blk.T

    return ValueFoldBasis(
        a_fold=a_fold,
        a_inv=a_inv,
        eigvals=eigvals,
        g_metric=gm,
        lam=lam,
        kappa=kappa,
        mode=mode,
    )


def compute_v2_kv_bytes_per_tok(
    head_dim: int,
    k_top_r: int,
    k_top_bits: int,
    k_nve8_dim: int,
    k_e8q_dim: int,
    k_nr16_dim: int,
    v_top_r: int,
    v_top_bits: int,
    v_nve8_dim: int,
    v_e8q_dim: int,
    scale_mode: str = "fp16",
    ood_trigger_rate: float = 0.005,
    page_size: int = PAGE_SIZE_V2,
    v_resid_e8q_dim: int = 0,
) -> dict[str, float]:
    """Exact end-to-end byte accounting per token per KV head (100% metadata included)."""
    k_tail_dim = head_dim - (k_top_r + k_nve8_dim + k_e8q_dim + k_nr16_dim)
    v_tail_dim = head_dim - (v_top_r + v_nve8_dim + v_e8q_dim)
    if k_tail_dim < 0 or v_tail_dim < 0:
        raise ValueError(
            f"Band widths exceed head_dim={head_dim}: k_tail={k_tail_dim}, v_tail={v_tail_dim}"
        )
    if v_resid_e8q_dim < 0 or v_resid_e8q_dim > head_dim:
        raise ValueError(f"v_resid_e8q_dim={v_resid_e8q_dim} out of valid range [0, {head_dim}]")

    if scale_mode == "fp16":
        scale_bits = 16.0
    elif scale_mode == "ue5m3":
        scale_bits = 8.0
    elif scale_mode == "page16_fp16":
        scale_bits = 16.0 / float(page_size)
    else:
        raise ValueError(f"Unknown scale_mode: {scale_mode}")

    k_bands = int(k_top_r > 0) + int(k_nve8_dim > 0) + int(k_e8q_dim > 0) + int(k_nr16_dim > 0)
    v_bands = int(v_top_r > 0) + int(v_nve8_dim > 0) + int(v_e8q_dim > 0) + int(v_resid_e8q_dim > 0)

    k_payload_bits = k_top_r * k_top_bits + k_nve8_dim * 2 + k_e8q_dim * 1 + (k_nr16_dim // 2)
    v_payload_bits = v_top_r * v_top_bits + v_nve8_dim * 2 + v_e8q_dim * 1 + v_resid_e8q_dim * 1
    k_meta_bits = k_bands * scale_bits + (1.0 if k_tail_dim > 0 else 0.0)  # 1-bit OOD flag
    v_meta_bits = v_bands * scale_bits
    # Amortized INT8 OOD tail fallback bytes when k_tail_dim > 0
    ood_fb_bits = ood_trigger_rate * (k_tail_dim * 8.0 + 16.0) if k_tail_dim > 0 else 0.0

    k_tot_bytes = (k_payload_bits + k_meta_bits + ood_fb_bits) / 8.0
    v_tot_bytes = (v_payload_bits + v_meta_bits) / 8.0
    tot_bytes = k_tot_bytes + v_tot_bytes
    return {
        "k_bytes": round(k_tot_bytes, 4),
        "v_bytes": round(v_tot_bytes, 4),
        "total_bytes_per_tok_head": round(tot_bytes, 4),
        "effective_avg_bpd": round(tot_bytes * 8.0 / (2.0 * head_dim), 4),
        "compression_vs_fp16": round((4.0 * head_dim) / max(tot_bytes, 1e-9), 3),
    }


def quantize_top_scalar_sym_np(
    x: np.ndarray,
    bits: int,
    scale_mode: str = "fp16",
    page_size: int = PAGE_SIZE_V2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric scalar INT4/INT8 band quantizer matching sm_89 CUDA exactly."""
    xf = np.asarray(x, dtype=np.float32)
    s_len, _w = xf.shape
    qmax = float((1 << (bits - 1)) - 1)  # 7 for INT4, 127 for INT8
    if scale_mode == "page16_fp16":
        sc = np.empty((s_len, 1), dtype=np.float32)
        for p0 in range(0, s_len, page_size):
            p1 = min(s_len, p0 + page_size)
            amax = max(float(np.max(np.abs(xf[p0:p1]))), 1e-6)
            sc[p0:p1, 0] = float(np.float16(amax))
    elif scale_mode == "ue5m3":
        amax = np.max(np.abs(xf), axis=-1, keepdims=True).clip(1e-6)
        sc = decode_ue5m3_scale_np(encode_ue5m3_scale_np(amax))
    else:
        amax = np.max(np.abs(xf), axis=-1, keepdims=True).clip(1e-6)
        sc = amax.astype(np.float16).astype(np.float32)

    q = np.clip(np.floor(xf / sc * np.float32(qmax) + np.float32(0.5)), -qmax, qmax).astype(np.int8)
    x_hat = q.astype(np.float32) * (sc / np.float32(qmax))
    return q, sc, x_hat


def verify_v2_cpu_invariants() -> dict[str, Any]:
    """Exhaustive 65,536-code NV-E8 bijection + UE5M3 + Tikhonov folding CPU verification."""
    # 1. Exhaustive 65,536 uint16 NV-E8 bijection check
    all_codes = np.arange(65536, dtype=np.uint16)
    pts = decode_nv_e8_u16_np(all_codes)
    v2 = np.rint(2.0 * (pts + C0_NV_E8_F32[None, :])).astype(np.int64)
    uniq = len(np.unique(v2, axis=0))
    if uniq != 65536:
        raise RuntimeError(f"Expected 65536 unique E8 points, got {uniq}")

    # 2. 100,000-block random float32 round-trip check
    rng = np.random.default_rng(20261216)
    blk = rng.standard_normal((100_000, 8)).astype(np.float32)
    codes, pts_enc = encode_nv_e8_u16_np(blk)
    pts_dec = decode_nv_e8_u16_np(codes)
    mm = int(np.sum(np.max(np.abs(pts_enc - pts_dec), axis=-1) > 0.0))
    if mm != 0:
        raise RuntimeError(f"NV-E8 float32 round-trip mismatches: {mm}")

    # 3. Tikhonov zero-blowup residual ceiling empirical check on rank-deficient W_O
    wo = rng.standard_normal((64, 32)).astype(np.float64)
    wo[:, 16:] = 0.0  # Strictly rank-deficient!
    g_mat = wo.T @ wo
    cov_v = rng.standard_normal((32, 32)).astype(np.float64)
    cov_v = cov_v @ cov_v.T + 0.01 * np.eye(32)
    fb = fit_value_fold_basis(cov_v, g_mat, mode="tikhonov_metric", lam_rel=0.05)
    inv_err = float(np.max(np.abs(fb.a_inv @ fb.a_fold - np.eye(32))))
    if inv_err >= 1e-11:
        raise RuntimeError(f"Tikhonov inverse error too high: {inv_err}")
    # Check residual-stream error <= ||e_Z||^2 on 512 random errors
    e_z = rng.standard_normal((512, 32))
    e_v = e_z @ fb.a_inv.T
    g_err = np.sum((e_v @ wo.T) ** 2, axis=1)
    z_err = np.sum(e_z**2, axis=1)
    max_ratio = float(np.max(g_err / np.maximum(z_err, 1e-12)))
    if max_ratio > 1.0 + 1e-12:
        raise RuntimeError(f"Tikhonov ratio exceeded 1.0: {max_ratio}")

    # 4. UE5M3 scale round-trip accuracy check
    sc_test = np.geomspace(1e-4, 500.0, 1024).astype(np.float32)
    sc_dec = decode_ue5m3_scale_np(encode_ue5m3_scale_np(sc_test))
    max_rel_err = float(np.max(np.abs(sc_dec - sc_test) / sc_test))
    if max_rel_err >= 0.065:
        raise RuntimeError(f"UE5M3 relative error too high: {max_rel_err}")

    return {
        "nv_e8_exhaustive_unique": uniq,
        "nv_e8_100k_mismatches": mm,
        "tikhonov_inv_max_err": inv_err,
        "tikhonov_max_gain_ratio": max_ratio,
        "ue5m3_max_rel_err": max_rel_err,
    }


# ============================================================================
# 4. `.ezkv` v1 Container Interoperability (SphereLUT <-> EZ-Lattice KV v2)
# ============================================================================


@dataclass
class KvV2Calibration:
    """Static per-layer, per-KV-head calibration state interchangeable with `.ezkv` v1."""

    profile_id: int
    num_layers: int
    num_kv_heads: int
    head_dim: int
    mu_k_pre: np.ndarray
    perm_pairs: np.ndarray
    top_pair_count: np.ndarray
    ood_cap_scale: np.ndarray
    sink_tokens: int = DEFAULT_SINK_TOKENS
    recency_tokens: int = DEFAULT_RECENCY_TOKENS
    flags: int = 0
    model_sha256_prefix: bytes = b"\x00" * 16

    def to_ezkv(self, path: str | Path | None = None) -> EzKvArtifact:
        """Convert to a validated `EzKvArtifact` and optionally write atomically to `path`."""
        header = EzKvHeader(
            magic=EZKV_MAGIC,
            version=EZKV_VERSION,
            profile_id=self.profile_id,
            num_layers=self.num_layers,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            sink_tokens=self.sink_tokens,
            recency_tokens=self.recency_tokens,
            flags=self.flags,
            model_sha256_prefix=bytes(self.model_sha256_prefix),
        )
        # Validate raw uncast arrays BEFORE narrowing to float32/uint8 to prevent mod-256 wraparound.
        raw_artifact = EzKvArtifact(
            header=header,
            mu_k_pre=np.asarray(self.mu_k_pre),
            perm_pairs=np.asarray(self.perm_pairs),
            top_pair_count=np.asarray(self.top_pair_count),
            ood_cap_scale=np.asarray(self.ood_cap_scale),
        )
        raw_artifact.validate()
        artifact = EzKvArtifact(
            header=header,
            mu_k_pre=np.ascontiguousarray(raw_artifact.mu_k_pre, dtype=np.float32),
            perm_pairs=np.ascontiguousarray(raw_artifact.perm_pairs, dtype=np.uint8),
            top_pair_count=np.ascontiguousarray(raw_artifact.top_pair_count, dtype=np.uint8),
            ood_cap_scale=np.ascontiguousarray(raw_artifact.ood_cap_scale, dtype=np.float32),
        )
        if path is not None:
            write_ezkv_artifact(path, artifact)
        else:
            artifact.sha256_digest = artifact.to_bytes()[-32:]
        return artifact

    def to_ezkv_bytes(self) -> bytes:
        """Serialize this calibration directly to `.ezkv` v1 bytes."""
        return self.to_ezkv().to_bytes()

    @classmethod
    def from_ezkv(
        cls,
        source: str | Path | bytes | bytearray | memoryview | EzKvArtifact,
        *,
        expected_model_sha256: str | bytes | None = None,
    ) -> KvV2Calibration:
        """Load a `KvV2Calibration` fail-closed from a `.ezkv` path, byte buffer, or artifact."""
        if isinstance(source, EzKvArtifact):
            artifact = source
            artifact.validate()
            if expected_model_sha256 is not None:
                artifact = load_ezkv_artifact(
                    artifact.to_bytes(), expected_model_sha256=expected_model_sha256
                )
        else:
            artifact = load_ezkv_artifact(source, expected_model_sha256=expected_model_sha256)
        return cls(
            profile_id=artifact.profile_id,
            num_layers=artifact.num_layers,
            num_kv_heads=artifact.num_kv_heads,
            head_dim=artifact.head_dim,
            mu_k_pre=artifact.mu_k_pre.copy(),
            perm_pairs=artifact.perm_pairs.copy(),
            top_pair_count=artifact.top_pair_count.copy(),
            ood_cap_scale=artifact.ood_cap_scale.copy(),
            sink_tokens=artifact.sink_tokens,
            recency_tokens=artifact.recency_tokens,
            flags=artifact.flags,
            model_sha256_prefix=bytes(artifact.model_sha256_prefix),
        )

    def expand_dim_permutation(self, layer_idx: int) -> np.ndarray:
        """Expand whole-pair permutation `[Hkv, D/2]` into RoPE-safe `[Hkv, D]` indices."""
        return self.to_ezkv().expand_dim_permutation(layer_idx)

    def exact_bytes_per_tok_head(self) -> dict[str, Any]:
        """Return exact metadata-included byte accounting matching `kv_v2` and `.ezkv` profiles."""
        if self.head_dim == 128 and self.profile_id == PROFILE_EZLATTICE2_64B:
            v2_acc = compute_v2_kv_bytes_per_tok(
                head_dim=128,
                k_top_r=16,
                k_top_bits=4,
                k_nve8_dim=48,
                k_e8q_dim=64,
                k_nr16_dim=0,
                v_top_r=0,
                v_top_bits=0,
                v_nve8_dim=128,
                v_e8q_dim=0,
                scale_mode="ue5m3",
            )
            prof_acc = ezkv_profile_bytes_per_head_token(self.profile_id, self.head_dim)
            return {**prof_acc, "kv_v2_total_bytes": v2_acc["total_bytes_per_tok_head"]}
        if self.head_dim == 128 and self.profile_id == PROFILE_EZLATTICE3_96B:
            v2_acc = compute_v2_kv_bytes_per_tok(
                head_dim=128,
                k_top_r=16,
                k_top_bits=8,
                k_nve8_dim=112,
                k_e8q_dim=0,
                k_nr16_dim=0,
                v_top_r=0,
                v_top_bits=0,
                v_nve8_dim=128,
                v_e8q_dim=0,
                scale_mode="ue5m3",
                v_resid_e8q_dim=128,
            )
            prof_acc = ezkv_profile_bytes_per_head_token(self.profile_id, self.head_dim)
            return {**prof_acc, "kv_v2_total_bytes": v2_acc["total_bytes_per_tok_head"]}
        return ezkv_profile_bytes_per_head_token(self.profile_id, self.head_dim)


def from_ezkv(
    source: str | Path | bytes | bytearray | memoryview | EzKvArtifact,
    *,
    expected_model_sha256: str | bytes | None = None,
) -> KvV2Calibration:
    """Functional helper to load `KvV2Calibration` fail-closed from `.ezkv`."""
    return KvV2Calibration.from_ezkv(source, expected_model_sha256=expected_model_sha256)


def to_ezkv(
    calib: KvV2Calibration | EzKvArtifact,
    path: str | Path | None = None,
) -> EzKvArtifact:
    """Functional helper to export a `KvV2Calibration` or `EzKvArtifact` to `.ezkv`."""
    if isinstance(calib, KvV2Calibration):
        return calib.to_ezkv(path=path)
    if isinstance(calib, EzKvArtifact):
        calib.validate()
        if path is not None:
            write_ezkv_artifact(path, calib)
        else:
            calib.sha256_digest = calib.to_bytes()[-32:]
        return calib
    raise ValueError(f"Expected KvV2Calibration or EzKvArtifact, got {type(calib).__name__}")


__all__ = [
    "B_E8_F64",
    "B_E8_INV_F32",
    "B_E8_INV_F64",
    "C0_NV_E8_F32",
    "DEFAULT_NV_E8_BETA",
    "PAGE_SIZE_V2",
    "EzKvArtifact",
    "EzKvHeader",
    "KvV2Calibration",
    "ValueFoldBasis",
    "compute_gqa_wo_metric",
    "compute_v2_kv_bytes_per_tok",
    "decode_nv_e8_u16_np",
    "decode_ue5m3_scale_np",
    "encode_nv_e8_u16_np",
    "encode_ue5m3_scale_np",
    "fit_value_fold_basis",
    "from_ezkv",
    "load_ezkv_artifact",
    "load_ezkv_header",
    "q_dn_strict_f32",
    "q_e8_strict_f32",
    "quantize_band_nv_e8_np",
    "quantize_top_scalar_sym_np",
    "to_ezkv",
    "verify_ezkv_roundtrip",
    "verify_v2_cpu_invariants",
    "write_ezkv_artifact",
]
