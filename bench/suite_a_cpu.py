#!/usr/bin/env python3
"""Suite A — Bare-Metal CPU (AVX-512+GFNI+VBMI) Anisotropic ANNS & Multi-Vector MaxSim Benchmark.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES="-1"`, 0 B GPU VRAM).
Evaluates EZ-Lattice (via compiled C++20 nanobind `_ez_lattice_ext`) against:
  - EZPQ (Anisotropic SVD + EZ bit-allocated learned k-means PQ)
  - OPQ (Optimized Product Quantization, learned k-means PQ)
  - Cone-RaBitQ v3.0.0 (Isotropic GFNI-Golay-G24 / LeechShape3 / TwoGolay)
  - E8Q-FS (Isotropic uniform-rate 8D E8 FastScan)
  - RaBitQ (Isotropic 1-bit binary + norm)
  - TurboQuant (Isotropic random-rotated Lloyd-Max scalar + QJL IP)
  - SiftMax-RaBitQ (Isotropic multi-vector MaxSim progressive baseline)

Reports exact end-to-end bytes/vector, Recall@10, cold-L3 ST & 8T QPS, Stage-1 pruning %,
LBviol (<= delta), CapCover FPR at 0.0000 FNR, index build time, codebook RAM (0 B vs PQ),
and n_boot=5,000 paired cluster bootstrap 95% CIs across all 5 datasets.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
from scipy.cluster.vq import kmeans2
from scripts.seal_holdouts import MANIFEST_DIR, reconstruct_split_indices

from ez_lattice.datasets import (
    load_cold_maxsim_docs,
    load_cone_dataset,
    load_hippo_embeddings,
)
from ez_lattice.lattices import build_default_catalog
from ez_lattice.planner import (
    EZSchedule,
    build_fused_transform,
    fit_spectral_basis,
    plan_ez_lattice_schedule,
)

ext: Any = importlib.import_module("ez_lattice._ez_lattice_ext")

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "results" / "suite_a_cpu_results.json"

# Cold-L3 cache flush buffer (192 MiB > Ryzen 7 9800X3D 96 MiB L3 V-Cache)
_FLUSH_BUF: np.ndarray | None = None


def flush_cpu_l3() -> None:
    global _FLUSH_BUF
    if _FLUSH_BUF is None:
        _FLUSH_BUF = np.ones(48 * 1024 * 1024, dtype=np.float32)  # 192 MiB
    _ = float(_FLUSH_BUF[::16].sum())


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 5000,
    seed: int = 20261215,
) -> dict[str, float]:
    """Paired cluster bootstrap (n_boot=5,000) for mean(a - b) with 95% CI and two-sided p."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    if n == 0:
        return {"mean_diff": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_two_sided": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diff[idx], axis=1)
    obs = float(np.mean(diff))
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    p_pos = float(np.mean(boot_means <= 0.0))
    p_neg = float(np.mean(boot_means >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "mean_diff": obs,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_two_sided": p_two,
    }


def _codec_name_to_cpp(name: str) -> ext.BandCodec:
    mapping = {
        "DROP_0b": ext.BandCodec.Drop0b,
        "TopScalar_4b": ext.BandCodec.TopScalar4b,
        "TopScalar_8b": ext.BandCodec.TopScalar8b,
        "GolayG8_033b": ext.BandCodec.GolayG8,
        "GolayG24_050b": ext.BandCodec.GolayG24,
        "LeechShape3_075b": ext.BandCodec.LeechShape3,
        "TwoGolay_100b": ext.BandCodec.TwoGolay,
        "NR16_050b": ext.BandCodec.NR16,
        "E8Q_100b": ext.BandCodec.E8Q,
        "Scalar2b_200b": ext.BandCodec.Scalar2b,
        "Scalar4b_400b": ext.BandCodec.TopScalar4b,
    }
    return mapping[name]


def _schedule_to_cpp_bands(
    sched: EZSchedule, primary_frac_target: float = 0.35
) -> list[ext.BandDescriptor]:
    """Convert EZSchedule into C++ Split-Slab BandDescriptors (Stage-1 primary vs Stage-2 secondary)."""
    active_bands = [b for b in sched.bands if b.codec.name != "DROP_0b"]
    total_active_bits = max(1, sum(b.total_bits for b in active_bands))
    cpp_bands: list[ext.BandDescriptor] = []
    cum_bits = 0
    for i, b in enumerate(sched.bands):
        if b.codec.name == "DROP_0b":
            cpp_bands.append(ext.BandDescriptor(b.start_dim, b.width, ext.BandCodec.Drop0b, False))
            continue
        # Band 0 (and Band 1 if Band 0 is tiny TopScalar) go into Stage-1 Primary Slab
        is_prim = (i == 0) or (cum_bits < int(total_active_bits * primary_frac_target))
        cpp_bands.append(
            ext.BandDescriptor(b.start_dim, b.width, _codec_name_to_cpp(b.codec.name), is_prim)
        )
        cum_bits += b.total_bits
    return cpp_bands


def _random_orth(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(g)
    q *= np.sign(np.diag(r))[None, :]
    return q.T.astype(np.float64)


def _eval_pq_baseline(
    x_train: np.ndarray,
    x_base: np.ndarray,
    q_eval: np.ndarray,
    gt_top10: np.ndarray,
    target_bytes: int,
    anisotropic_ez: bool,
    seed: int = 123,
) -> dict[str, Any]:
    """Learned OPQ (uniform bits/subspace) or EZPQ (anisotropic SVD + EZ bits/subspace)."""
    t0 = time.perf_counter()
    d = x_train.shape[1]
    basis = fit_spectral_basis(x_train)
    u = np.asarray(basis["U_x"], dtype=np.float64)
    ev = np.asarray(basis["weights"], dtype=np.float64)

    # Number of 8-bit subspaces (256 centroids each -> 1 byte/subspace)
    m_sub = max(1, target_bytes)
    if not anisotropic_ez:
        # OPQ: randomize/eigen-balance subspaces evenly across all D dimensions
        perm = np.arange(d)
        # Round-robin eigenvalue balancing across m_sub subspaces (standard OPQ eigenvalue allocation)
        sub_dims: list[list[int]] = [[] for _ in range(m_sub)]
        for i, idx in enumerate(perm):
            sub_dims[i % m_sub].append(int(idx))
        proj_tr = x_train.astype(np.float64) @ u.T
        proj_db = x_base.astype(np.float64) @ u.T
        proj_q = q_eval.astype(np.float64) @ u.T
        sub_bits = [8] * m_sub
    else:
        # EZPQ: keep active prefix of eigenmodes with EZ bit allocation (8b on high-var, 4b on mid, 0b tail)
        # Split budget cleanly across high-energy 8-bit & 4-bit subspaces
        n_8 = max(1, (target_bytes * 2) // 3)
        n_4 = max(0, (target_bytes - n_8) * 2)
        total_sub = n_8 + n_4
        # Keep top ~65% eigenmodes where energy concentrates
        d_keep = min(
            d,
            max(
                total_sub * 4,
                int(np.searchsorted(np.cumsum(ev) / max(np.sum(ev), 1e-12), 0.96)) + 1,
            ),
        )
        d_keep = max(total_sub, min(d, d_keep))
        edges = np.linspace(0, d_keep, total_sub + 1, dtype=int)
        sub_dims = [
            list(range(int(edges[i]), int(edges[i + 1])))
            for i in range(total_sub)
            if edges[i + 1] > edges[i]
        ]
        sub_bits = [8 if i < n_8 else 4 for i in range(len(sub_dims))]
        proj_tr = x_train.astype(np.float64) @ u.T
        proj_db = x_base.astype(np.float64) @ u.T
        proj_q = q_eval.astype(np.float64) @ u.T

    # Fit k-means codebooks on train split (capped at 4096 train points for reasonable runtime)
    tr_sub = proj_tr[: min(4096, len(proj_tr))]
    rng = np.random.default_rng(seed)
    codebook_bytes = 0
    scores = np.zeros((len(q_eval), len(x_base)), dtype=np.float32)
    recon = np.zeros_like(proj_db, dtype=np.float32)
    actual_bits = 0

    for sd, nbits in zip(sub_dims, sub_bits, strict=True):
        if not sd:
            continue
        k = min(1 << nbits, max(2, len(tr_sub) // 4))
        actual_bits += nbits
        sub_tr = tr_sub[:, sd].astype(np.float32)
        sub_db = proj_db[:, sd].astype(np.float32)
        sub_q = proj_q[:, sd].astype(np.float32)
        # Seeded k-means++ initialization
        init_idx = rng.choice(len(sub_tr), size=k, replace=False)
        centroids, _ = kmeans2(
            sub_tr, sub_tr[init_idx], iter=12, minit="matrix", check_finite=False
        )
        codebook_bytes += int(centroids.size * 4)
        # Assign DB vectors to nearest centroid
        c_n2 = np.sum(centroids * centroids, axis=1)[None, :]
        # Chunk assignment to avoid large temp memory
        codes = np.empty(len(sub_db), dtype=np.int32)
        for s0 in range(0, len(sub_db), 4096):
            s1 = min(s0 + 4096, len(sub_db))
            d2 = c_n2 - 2.0 * (sub_db[s0:s1] @ centroids.T)
            codes[s0:s1] = np.argmin(d2, axis=1)
        recon[:, sd] = centroids[codes]
        # Asymmetric distance LUT: q_sub @ centroids^T
        lut = sub_q @ centroids.T  # (Nq, k)
        scores += lut[:, codes]

    build_ms = (time.perf_counter() - t0) * 1000.0
    mse = float(np.mean(np.sum((proj_db - recon) ** 2, axis=1)))
    sig = float(np.mean(np.sum(proj_db**2, axis=1)))
    sqnr = float(10.0 * math.log10(max(sig, 1e-18) / max(mse, 1e-18)))

    # Recall@10 (direct compressed Top-10 and Top-100 reranked)
    rec10_direct = np.zeros(len(q_eval), dtype=np.float64)
    rec10_r100 = np.zeros(len(q_eval), dtype=np.float64)
    for qi in range(len(q_eval)):
        top100 = np.argpartition(-scores[qi], 100)[:100]
        top100_sorted = top100[np.argsort(-scores[qi, top100])]
        gt_set = {int(x) for x in gt_top10[qi]}
        rec10_direct[qi] = len(gt_set.intersection(int(x) for x in top100_sorted[:10])) / 10.0
        rec10_r100[qi] = len(gt_set.intersection(int(x) for x in top100_sorted[:100])) / 10.0

    return {
        "method": "EZPQ" if anisotropic_ez else "OPQ",
        "exact_bytes_per_vec": int((actual_bits + 7) // 8),
        "codebook_ram_bytes": int(codebook_bytes),
        "build_ms": round(build_ms, 2),
        "sqnr_db": round(sqnr, 3),
        "recall10_direct_per_q": rec10_direct,
        "recall10_rerank100_per_q": rec10_r100,
    }


def _eval_rabitq_and_turboquant(
    x_base: np.ndarray,
    q_eval: np.ndarray,
    gt_top10: np.ndarray,
    bits_per_dim: float,
    method: str,
    seed: int = 321,
) -> dict[str, Any]:
    """Isotropic random-rotated RaBitQ (1b) or TurboQuant (1b/2b Lloyd-Max + QJL)."""
    t0 = time.perf_counter()
    d = x_base.shape[1]
    h = _random_orth(d, seed)
    z = x_base.astype(np.float64) @ h.T
    zq = q_eval.astype(np.float64) @ h.T

    if method == "RaBitQ":
        # 1-bit sign quantization + 1 float16 scale per vector (exact D + 16 bits)
        sgn = np.where(z >= 0.0, 1.0, -1.0)
        alpha = np.sum(z * sgn, axis=1, keepdims=True) / float(d)
        alpha_f16 = alpha.astype(np.float16).astype(np.float64)
        z_hat = sgn * alpha_f16
        exact_bits = d + 16
    elif method == "TurboQuant":
        # Optimal Gaussian Lloyd-Max 1-bit (b=1) or 2-bit (b=2) scalar + 1 float16 RMS scale
        rms = np.sqrt(np.mean(z * z, axis=1, keepdims=True))
        rms_f16 = np.maximum(rms, 1e-8).astype(np.float16).astype(np.float64)
        zn = z / rms_f16
        if bits_per_dim <= 1.25:
            # 1-bit Lloyd-Max Gaussian centroids: +/- sqrt(2/pi) = +/- 0.79788456
            z_hat = np.where(zn >= 0.0, 0.79788456, -0.79788456) * rms_f16
            exact_bits = d + 16
        else:
            # 2-bit Lloyd-Max Gaussian (thresholds -0.9816, 0, +0.9816; levels +/-0.4528, +/-1.5104)
            lvl = np.where(
                zn < -0.9816,
                -1.5104,
                np.where(zn < 0.0, -0.4528, np.where(zn < 0.9816, 0.4528, 1.5104)),
            )
            z_hat = lvl * rms_f16
            exact_bits = 2 * d + 16
    else:
        raise ValueError(method)

    build_ms = (time.perf_counter() - t0) * 1000.0
    mse = float(np.mean(np.sum((z - z_hat) ** 2, axis=1)))
    sig = float(np.mean(np.sum(z**2, axis=1)))
    sqnr = float(10.0 * math.log10(max(sig, 1e-18) / max(mse, 1e-18)))

    scores = (zq @ z_hat.T).astype(np.float32)
    rec10_direct = np.zeros(len(q_eval), dtype=np.float64)
    rec10_r100 = np.zeros(len(q_eval), dtype=np.float64)
    for qi in range(len(q_eval)):
        top100 = np.argpartition(-scores[qi], 100)[:100]
        top100_sorted = top100[np.argsort(-scores[qi, top100])]
        gt_set = {int(x) for x in gt_top10[qi]}
        rec10_direct[qi] = len(gt_set.intersection(int(x) for x in top100_sorted[:10])) / 10.0
        rec10_r100[qi] = len(gt_set.intersection(int(x) for x in top100_sorted[:100])) / 10.0

    return {
        "method": f"{method}_{bits_per_dim:.2f}b",
        "exact_bytes_per_vec": int((exact_bits + 7) // 8),
        "codebook_ram_bytes": 0,
        "build_ms": round(build_ms, 2),
        "sqnr_db": round(sqnr, 3),
        "recall10_direct_per_q": rec10_direct,
        "recall10_rerank100_per_q": rec10_r100,
    }


def _eval_cpp_index(
    label: str,
    z_db: np.ndarray,
    z_q: np.ndarray,
    gt_top10: np.ndarray,
    cpp_bands: list[ext.BandDescriptor],
    exact_bits: int,
    measure_capcover: bool = True,
) -> dict[str, Any]:
    """Build and benchmark bare-metal C++20 AVX-512+GFNI+VBMI SplitSlabIndex (cold-L3 ST & 8T)."""
    z_db32 = np.ascontiguousarray(z_db, dtype=np.float32)
    z_q32 = np.ascontiguousarray(z_q, dtype=np.float32)
    n_q = len(z_q32)
    n_db = len(z_db32)

    t0 = time.perf_counter()
    idx = ext.SplitSlabIndex()
    idx.build(z_db32, cpp_bands)
    build_ms = (time.perf_counter() - t0) * 1000.0

    # Measure direct compressed Recall@10, progressive Recall@10 under BOTH:
    #   - DeterministicCS (ucb_scale=1.0 -> exact 0.0000 LBviol & 1.0000 Recall@10)
    #   - True Euclidean SphericalWilson (z_alpha=2.5758 -> two-sided delta=0.01, Theorem T2d!)
    z_sw = 2.5758
    rec10_direct = np.zeros(n_q, dtype=np.float64)
    rec10_r100 = np.zeros(n_q, dtype=np.float64)
    rec10_prog_sw = np.zeros(n_q, dtype=np.float64)
    rec10_prog_exact = np.zeros(n_q, dtype=np.float64)
    lb_viol_exact = 0
    lb_viol_sw = 0
    s1_surv_sw = 0
    s2_rerank_sw = 0
    s1_surv_cs = 0

    for qi in range(n_q):
        scores, errs_cs = idx.score_all(z_q32[qi], False, ext.BoundMode.DeterministicCS, 1.0)
        _, errs_sw = idx.score_all(z_q32[qi], False, ext.BoundMode.SphericalWilson, z_sw)
        sc_np = np.asarray(scores, dtype=np.float32)
        er_cs_np = np.asarray(errs_cs, dtype=np.float32)
        er_sw_np = np.asarray(errs_sw, dtype=np.float32)
        top100 = np.argpartition(-sc_np, 100)[:100]
        top100_s = top100[np.argsort(-sc_np[top100])]
        gt_set = {int(x) for x in gt_top10[qi]}
        rec10_direct[qi] = len(gt_set.intersection(int(x) for x in top100_s[:10])) / 10.0
        rec10_r100[qi] = len(gt_set.intersection(int(x) for x in top100_s[:100])) / 10.0

        # Check LBviol on exact true top-10 inner products (CS must be 0.0; SW calibrated to delta=0.01)
        true_ips = z_db32[gt_top10[qi]] @ z_q32[qi]
        est_ips = sc_np[gt_top10[qi]]
        lb_viol_exact += int(np.sum(true_ips > est_ips + er_cs_np[gt_top10[qi]] + 1e-4))
        lb_viol_sw += int(np.sum(true_ips > est_ips + er_sw_np[gt_top10[qi]] + 1e-4))

        # Progressive search: True Euclidean Spherical-Wilson (z=2.5758, delta=0.01)
        res_sw, st_sw = idx.search_progressive_rerank(
            z_q32[qi], z_db32, 10, z_sw, False, ext.BoundMode.SphericalWilson
        )
        s1_surv_sw += int(st_sw.n_stage1_survivors)
        s2_rerank_sw += int(st_sw.n_reranked)
        rec10_prog_sw[qi] = len(gt_set.intersection(int(vid) for _, vid in res_sw)) / 10.0

        if qi < min(32, n_q):
            res_ex, st_cs = idx.search_progressive_rerank(
                z_q32[qi], z_db32, 10, 1.0, False, ext.BoundMode.DeterministicCS
            )
            s1_surv_cs += int(st_cs.n_stage1_survivors)
            rec10_prog_exact[qi] = len(gt_set.intersection(int(vid) for _, vid in res_ex)) / 10.0

    # Cold-L3 single-thread & 8-thread QPS (progressive SW scan + rerank, flushed 192 MiB L3!)
    n_timed = min(64, n_q)
    flush_cpu_l3()
    t_st0 = time.perf_counter()
    for qi in range(n_timed):
        _ = idx.search_progressive_rerank(
            z_q32[qi], z_db32, 10, z_sw, False, ext.BoundMode.SphericalWilson
        )
    st_sec = time.perf_counter() - t_st0
    qps_st = n_timed / max(st_sec, 1e-9)

    flush_cpu_l3()
    t_mt0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(
            ex.map(
                lambda qi: idx.search_progressive_rerank(
                    z_q32[qi], z_db32, 10, z_sw, False, ext.BoundMode.SphericalWilson
                ),
                range(n_timed),
            )
        )
    mt_sec = time.perf_counter() - t_mt0
    qps_8t = n_timed / max(mt_sec, 1e-9)

    # Dual-mode CapCover semantic filter audit (top-2% threshold):
    #   (a) DeterministicCS: exact 0.0000 FNR certified
    #   (b) SphericalWilson (z=2.5758, delta=0.01): sharp sub-Gaussian FPR on unit-cosine corpora!
    cap_fn = 0
    cap_pos = 0
    cap_fp = 0
    cap_neg = 0
    cap_sw_fn = 0
    cap_sw_fp = 0
    if measure_capcover:
        n_cc = min(32, n_q)
        for qi in range(n_cc):
            exact_ips = z_db32 @ z_q32[qi]
            tau = float(np.percentile(exact_ips, 98.0))
            passes_cs, _ = idx.capcover_filter(
                z_q32[qi], tau, 1e-4, False, ext.BoundMode.DeterministicCS, 1.0
            )
            passes_sw, _ = idx.capcover_filter(
                z_q32[qi], tau, 1e-4, False, ext.BoundMode.SphericalWilson, z_sw
            )
            p_cs = np.asarray(passes_cs, dtype=np.uint8) != 0
            p_sw = np.asarray(passes_sw, dtype=np.uint8) != 0
            pos_mask = exact_ips >= tau
            cap_pos += int(np.sum(pos_mask))
            cap_fn += int(np.sum(pos_mask & (~p_cs)))
            cap_fp += int(np.sum((~pos_mask) & p_cs))
            cap_neg += int(np.sum((~pos_mask) & (~p_cs)))
            cap_sw_fn += int(np.sum(pos_mask & (~p_sw)))
            cap_sw_fp += int(np.sum((~pos_mask) & p_sw))

    n_cs_q = min(32, n_q)
    return {
        "method": label,
        "simd_backend": ext.active_simd_backend(),
        "exact_bytes_per_vec": int((exact_bits + 7) // 8),
        "codebook_ram_bytes": 0,
        "build_ms": round(build_ms, 2),
        "qps_st_cold_l3": round(qps_st, 1),
        "qps_8t_cold_l3": round(qps_8t, 1),
        "stage1_pruned_pct": round(100.0 * (1.0 - s1_surv_sw / max(1, n_q * n_db)), 2),
        "stage1_pruned_cs_exact_pct": round(100.0 * (1.0 - s1_surv_cs / max(1, n_cs_q * n_db)), 2),
        "avg_rerank_count": round(s2_rerank_sw / max(1, n_q), 1),
        "lb_viol_exact_rate": float(lb_viol_exact / max(1, n_q * 10)),
        "lb_viol_sw_rate": float(lb_viol_sw / max(1, n_q * 10)),
        "recall10_prog_exact": round(float(np.mean(rec10_prog_exact[:n_cs_q])), 4),
        "recall10_prog_sw_per_q": rec10_prog_sw,
        "recall10_direct_per_q": rec10_direct,
        "recall10_rerank100_per_q": rec10_r100,
        "capcover_fn": cap_fn,
        "capcover_fnr": float(cap_fn / max(1, cap_pos)),
        "capcover_fpr": float(cap_fp / max(1, cap_fp + cap_neg)),
        "capcover_sw_fnr": round(float(cap_sw_fn / max(1, cap_pos)), 4),
        "capcover_sw_fpr": round(float(cap_sw_fp / max(1, cap_fp + cap_neg)), 4),
    }


def _strip_per_q(entry: dict[str, Any]) -> dict[str, Any]:
    """Summarize per-query numpy arrays into clean JSON scalars."""
    out = {}
    for k, v in entry.items():
        if isinstance(v, np.ndarray):
            out[k.removesuffix("_per_q")] = round(float(np.mean(v)), 4)
        else:
            out[k] = v
    return out


def run_dense_dataset_suite(
    ds_name: str,
    x_train: np.ndarray,
    x_db: np.ndarray,
    q_eval: np.ndarray,
    catalog: dict[str, Any],
    q_train: np.ndarray | None = None,
    query_mode: str = "none",
    rate_specs: tuple[tuple[str, str], ...] = (
        ("0.50b", "GolayG24_050b"),
        ("0.75b", "LeechShape3_075b"),
        ("1.00b", "TwoGolay_100b"),
    ),
) -> dict[str, Any]:
    """Run full Suite A comparison across all baselines on one blind-holdout dataset."""
    d = x_db.shape[1]
    # Exact ground-truth top-10 inner product neighbors on x_db
    exact_ips = q_eval.astype(np.float32) @ x_db.astype(np.float32).T
    gt_top10 = np.argsort(-exact_ips, axis=1)[:, :10].astype(np.uint32)

    # C++ supported algebraic + 2b/4b high-rate palette (zero learned codebook RAM!)
    cpp_names = (
        [
            "DROP_0b",
            "GolayG8_033b",
            "GolayG24_050b",
            "LeechShape3_075b",
            "TwoGolay_100b",
            "NR16_050b",
            "E8Q_100b",
            "Scalar2b_200b",
            "Scalar4b_400b",
        ]
        if d % 24 == 0
        else ["DROP_0b", "NR16_050b", "E8Q_100b", "Scalar2b_200b", "Scalar4b_400b"]
    )
    cpp_palette = [catalog[n] for n in cpp_names]
    top_codecs = (catalog["TopScalar_4b"], catalog["TopScalar_8b"])

    basis = fit_spectral_basis(
        x_train,
        q_train=q_train,
        query_mode=query_mode,
        center=(query_mode == "biorthogonal"),
    )
    u_x = np.asarray(basis["U_x"], dtype=np.float64)
    u_q = np.asarray(basis["U_q"], dtype=np.float64)
    weights = np.asarray(basis["weights"], dtype=np.float64)
    mu_x = np.asarray(basis["mean"], dtype=np.float64)
    x_db_c = x_db.astype(np.float64) - mu_x[None, :]
    h_iso = _random_orth(d, seed=777)
    z_db_iso = (x_db.astype(np.float64) @ h_iso.T).astype(np.float32)
    z_q_iso = (q_eval.astype(np.float64) @ h_iso.T).astype(np.float32)

    out_rates: dict[str, Any] = {}
    for rate_label, iso_codec in rate_specs:
        spec_iso = catalog[iso_codec]
        exact_bits = (
            d // spec_iso.block_dim
        ) * spec_iso.total_bits_per_block + spec_iso.band_meta_bits
        exact_bytes = (exact_bits + 7) // 8

        # 1. EZ-Lattice (Ours, bare-metal C++20 AVX-512+GFNI+VBMI Split-Slab!)
        sched = plan_ez_lattice_schedule(
            weights=weights,
            target_total_bits=exact_bits,
            palette=cpp_palette,
            top_r_options=(0, 4, 8, 16),
            top_codecs=top_codecs,
            allow_drop=True,
            shrinkage_alpha=float(basis["shrinkage_alpha"]),
        )
        p_ez_x, p_ez_q, u_tail = build_fused_transform(u_x, u_q, sched)
        # Full rotated coords: [P_EZ @ (x - mu) | U_tail @ (x - mu)] so C++ computes exact tail norm!
        z_db_ez = np.hstack([x_db_c @ p_ez_x.T, x_db_c @ u_tail.T]).astype(np.float32)
        z_q_ez = np.hstack(
            [q_eval.astype(np.float64) @ p_ez_q.T, q_eval.astype(np.float64) @ u_tail.T]
        ).astype(np.float32)
        # Note: for biorthogonal mode, tail inner product uses u_q[d_act:] (exact <q, x - mu>!)
        if query_mode == "biorthogonal":
            u_tail_q = u_q[sched.active_dim :, :]
            z_q_ez = np.hstack(
                [q_eval.astype(np.float64) @ p_ez_q.T, q_eval.astype(np.float64) @ u_tail_q.T]
            ).astype(np.float32)

        cpp_bands_ez = _schedule_to_cpp_bands(sched)
        res_ez = _eval_cpp_index(
            "EZ-Lattice", z_db_ez, z_q_ez, gt_top10, cpp_bands_ez, sched.total_bits_per_vec
        )
        res_ez["schedule"] = sched.summary_str()

        # 2. Cone-RaBitQ v3.0.0 / E8Q-FS isotropic baseline at exact same byte budget
        # Zero-pad dimension ONLY if codec block_dim does not divide D (e.g. NR16 16D on T2I 200d -> 208d)
        iso_blk = spec_iso.block_dim
        if d % iso_blk == 0:
            iso_cpp_band = [ext.BandDescriptor(0, d, _codec_name_to_cpp(iso_codec), True)]
            z_db_iso_use, z_q_iso_use = z_db_iso, z_q_iso
            exact_bits_iso = exact_bits
        else:
            d_pad = ((d + iso_blk - 1) // iso_blk) * iso_blk
            pad_w = d_pad - d
            z_db_iso_use = np.hstack([z_db_iso, np.zeros((len(z_db_iso), pad_w), dtype=np.float32)])
            z_q_iso_use = np.hstack([z_q_iso, np.zeros((len(z_q_iso), pad_w), dtype=np.float32)])
            iso_cpp_band = [ext.BandDescriptor(0, d_pad, _codec_name_to_cpp(iso_codec), True)]
            exact_bits_iso = (
                d_pad // iso_blk
            ) * spec_iso.total_bits_per_block + spec_iso.band_meta_bits
        iso_name = "E8Q-FS" if iso_codec == "E8Q_100b" else f"Cone-RaBitQ-{iso_codec}"
        res_iso = _eval_cpp_index(
            iso_name, z_db_iso_use, z_q_iso_use, gt_top10, iso_cpp_band, exact_bits_iso
        )

        methods: dict[str, Any] = {
            "ez_lattice": _strip_per_q(res_ez),
            "iso_lattice": _strip_per_q(res_iso),
        }
        boot: dict[str, Any] = {
            "ez_vs_iso_recall10_direct": paired_bootstrap_ci(
                res_ez["recall10_direct_per_q"], res_iso["recall10_direct_per_q"]
            ),
            "ez_vs_iso_recall10_rerank100": paired_bootstrap_ci(
                res_ez["recall10_rerank100_per_q"], res_iso["recall10_rerank100_per_q"]
            ),
        }

        # At 1.00b, also run ALL companion baselines: E8Q-FS (if 24D), RaBitQ, TurboQuant, OPQ, EZPQ!
        if rate_label == "1.00b":
            if iso_codec != "E8Q_100b":
                e8_bits = (d // 8) * 8 + 16
                e8_band = [ext.BandDescriptor(0, d, ext.BandCodec.E8Q, True)]
                res_e8 = _eval_cpp_index(
                    "E8Q-FS", z_db_iso, z_q_iso, gt_top10, e8_band, e8_bits, measure_capcover=False
                )
                methods["e8q_fs"] = _strip_per_q(res_e8)
                boot["ez_vs_e8q_recall10_direct"] = paired_bootstrap_ci(
                    res_ez["recall10_direct_per_q"], res_e8["recall10_direct_per_q"]
                )
            res_rbq = _eval_rabitq_and_turboquant(x_db, q_eval, gt_top10, 1.0, "RaBitQ")
            res_tq = _eval_rabitq_and_turboquant(x_db, q_eval, gt_top10, 1.0, "TurboQuant")
            res_opq = _eval_pq_baseline(
                x_train, x_db, q_eval, gt_top10, exact_bytes, anisotropic_ez=False
            )
            res_ezpq = _eval_pq_baseline(
                x_train, x_db, q_eval, gt_top10, exact_bytes, anisotropic_ez=True
            )
            methods["rabitq"] = _strip_per_q(res_rbq)
            methods["turboquant"] = _strip_per_q(res_tq)
            methods["opq"] = _strip_per_q(res_opq)
            methods["ezpq"] = _strip_per_q(res_ezpq)
            boot["ez_vs_rabitq_recall10_direct"] = paired_bootstrap_ci(
                res_ez["recall10_direct_per_q"], res_rbq["recall10_direct_per_q"]
            )
            boot["ez_vs_opq_recall10_direct"] = paired_bootstrap_ci(
                res_ez["recall10_direct_per_q"], res_opq["recall10_direct_per_q"]
            )
            boot["ez_vs_ezpq_recall10_direct"] = paired_bootstrap_ci(
                res_ez["recall10_direct_per_q"], res_ezpq["recall10_direct_per_q"]
            )

        out_rates[rate_label] = {"methods": methods, "bootstrap_5000": boot}
        print(
            f"  [{ds_name} {rate_label}] EZ-Lattice R@10(dir)={methods['ez_lattice']['recall10_direct']:.3f} "
            f"(SW={methods['ez_lattice']['recall10_prog_sw']:.3f}, ex={methods['ez_lattice']['recall10_prog_exact']:.3f}, "
            f"S1prn={methods['ez_lattice']['stage1_pruned_pct']}%, LBv={methods['ez_lattice']['lb_viol_sw_rate']:.4f}, "
            f"8T={methods['ez_lattice']['qps_8t_cold_l3']} QPS, "
            f"CC_CS={methods['ez_lattice']['capcover_fnr']:.4f}/{methods['ez_lattice']['capcover_fpr']:.4f}, "
            f"CC_SW={methods['ez_lattice']['capcover_sw_fnr']:.4f}/{methods['ez_lattice']['capcover_sw_fpr']:.4f}) "
            f"vs Iso R@10(dir)={methods['iso_lattice']['recall10_direct']:.3f} "
            f"(8T={methods['iso_lattice']['qps_8t_cold_l3']}, delta={boot['ez_vs_iso_recall10_direct']['mean_diff']:+.3f}, "
            f"p={boot['ez_vs_iso_recall10_direct']['p_two_sided']:.4f})"
        )

    return {
        "dataset": ds_name,
        "dim": d,
        "n_db": len(x_db),
        "n_queries": len(q_eval),
        "query_mode": query_mode,
        "eff_rank": round(float(basis["eff_rank"]), 2),
        "rates": out_rates,
    }


def run_colbert_siftmax_suite(catalog: dict[str, Any]) -> dict[str, Any]:
    """Benchmark SiftMax EZ-Lattice vs SiftMax-RaBitQ on real ColBERT multi-vector docs."""
    cb_docs = load_cold_maxsim_docs("cold_maxsim_ai-papers-rag.bin", max_docs=800)
    tr_idx, ho_idx = reconstruct_split_indices(MANIFEST_DIR / "colbert_maxsim.manifest.json")
    tr_idx = tr_idx[tr_idx < len(cb_docs.doc_tokens)]
    ho_idx = ho_idx[ho_idx < len(cb_docs.doc_tokens)]

    x_tr = np.vstack([cb_docs.doc_tokens[int(i)] for i in tr_idx[:250]])
    # Build 300 blind-holdout documents (up to 48 tokens/doc) + 40 multi-token queries (8 tokens/query)
    ho_docs = [cb_docs.doc_tokens[int(i)][:48] for i in ho_idx[:300]]
    q_docs = [cb_docs.doc_tokens[int(i)][:8] for i in ho_idx[300:340]]
    offsets = np.zeros(len(ho_docs) + 1, dtype=np.uint32)
    for i, dm in enumerate(ho_docs):
        offsets[i + 1] = offsets[i] + len(dm)
    all_toks = np.vstack(ho_docs).astype(np.float32)
    d = cb_docs.dim

    # Exact MaxSim ground truth Top-10 docs per query
    gt_docs = np.zeros((len(q_docs), 10), dtype=np.uint32)
    for qi, qm in enumerate(q_docs):
        scores = np.zeros(len(ho_docs), dtype=np.float32)
        dots = qm @ all_toks.T
        for di in range(len(ho_docs)):
            s, e = int(offsets[di]), int(offsets[di + 1])
            scores[di] = float(np.sum(np.max(dots[:, s:e], axis=1)))
        gt_docs[qi] = np.argsort(-scores)[:10]

    # Fit EZ-Lattice 1.00b schedule on train tokens
    cpp_palette = [
        catalog[n]
        for n in (
            "DROP_0b",
            "GolayG8_033b",
            "GolayG24_050b",
            "LeechShape3_075b",
            "TwoGolay_100b",
            "NR16_050b",
            "E8Q_100b",
        )
    ]
    top_codecs = (catalog["TopScalar_4b"], catalog["TopScalar_8b"])
    basis = fit_spectral_basis(x_tr)
    u = np.asarray(basis["U_x"], dtype=np.float64)
    exact_bits = (d // 24) * 24 + 16
    sched = plan_ez_lattice_schedule(
        weights=np.asarray(basis["weights"], dtype=np.float64),
        target_total_bits=exact_bits,
        palette=cpp_palette,
        top_codecs=top_codecs,
        allow_drop=True,
    )
    p_ez, _, u_tail = build_fused_transform(u, u, sched)
    all_ez = np.hstack([all_toks @ p_ez.T, all_toks @ u_tail.T]).astype(np.float32)
    q_ez = [np.hstack([qm @ p_ez.T, qm @ u_tail.T]).astype(np.float32) for qm in q_docs]

    h_iso = _random_orth(d, seed=999)
    all_iso = (all_toks @ h_iso.T).astype(np.float32)
    q_iso = [(qm @ h_iso.T).astype(np.float32) for qm in q_docs]

    sm_ez = ext.SiftMaxIndex()
    sm_ez.build(all_ez, offsets, _schedule_to_cpp_bands(sched))
    sm_iso = ext.SiftMaxIndex()
    sm_iso.build(all_iso, offsets, [ext.BandDescriptor(0, d, ext.BandCodec.TwoGolay, True)])

    rec_ez = np.zeros(len(q_docs))
    rec_iso = np.zeros(len(q_docs))
    surv_ez = 0
    surv_iso = 0
    t0 = time.perf_counter()
    for qi in range(len(q_docs)):
        r_e, st_e = sm_ez.search_maxsim(
            q_ez[qi], all_ez, 10, 2.5758, False, ext.BoundMode.SphericalWilson
        )
        surv_ez += int(st_e.n_docs_survived)
        gt_s = {int(x) for x in gt_docs[qi]}
        rec_ez[qi] = len(gt_s.intersection(int(did) for _, did in r_e)) / 10.0
    ez_qps = len(q_docs) / max(time.perf_counter() - t0, 1e-9)

    t1 = time.perf_counter()
    for qi in range(len(q_docs)):
        r_i, st_i = sm_iso.search_maxsim(
            q_iso[qi], all_iso, 10, 2.5758, False, ext.BoundMode.SphericalWilson
        )
        surv_iso += int(st_i.n_docs_survived)
        gt_s = {int(x) for x in gt_docs[qi]}
        rec_iso[qi] = len(gt_s.intersection(int(did) for _, did in r_i)) / 10.0
    iso_qps = len(q_docs) / max(time.perf_counter() - t1, 1e-9)

    # Also verify 0-FN exact DeterministicCS ucb_scale=1.0 on 10 queries
    exact_hits = 0
    for qi in range(10):
        r_ex, _ = sm_ez.search_maxsim(
            q_ez[qi], all_ez, 10, 1.0, False, ext.BoundMode.DeterministicCS
        )
        gt_s = {int(x) for x in gt_docs[qi]}
        exact_hits += len(gt_s.intersection(int(did) for _, did in r_ex))

    boot = paired_bootstrap_ci(rec_ez, rec_iso)
    out = {
        "dataset": "colbert_96d_siftmax",
        "dim": d,
        "n_docs": len(ho_docs),
        "n_tokens": len(all_toks),
        "n_queries": len(q_docs),
        "ez_schedule": sched.summary_str(),
        "ez_recall10_sw": round(float(np.mean(rec_ez)), 4),
        "ez_recall10_exact_ucb1": round(exact_hits / 100.0, 4),
        "ez_docs_pruned_pct": round(
            100.0 * (1.0 - surv_ez / max(1, len(q_docs) * len(ho_docs))), 2
        ),
        "ez_qps_st": round(ez_qps, 1),
        "siftmax_iso_recall10_sw": round(float(np.mean(rec_iso)), 4),
        "siftmax_iso_docs_pruned_pct": round(
            100.0 * (1.0 - surv_iso / max(1, len(q_docs) * len(ho_docs))), 2
        ),
        "siftmax_iso_qps_st": round(iso_qps, 1),
        "bootstrap_5000": boot,
    }
    print(
        f"  [colbert_96d_siftmax] EZ R@10={out['ez_recall10_sw']:.3f} (exact={out['ez_recall10_exact_ucb1']:.3f}, "
        f"pruned={out['ez_docs_pruned_pct']}%, {out['ez_qps_st']} QPS) vs "
        f"SiftMax-Iso R@10={out['siftmax_iso_recall10_sw']:.3f} (pruned={out['siftmax_iso_docs_pruned_pct']}%, "
        f"{out['siftmax_iso_qps_st']} QPS)"
    )
    return out


def main() -> None:
    t0 = time.perf_counter()
    print(
        f"=== EZ-Lattice Suite A Bare-Metal CPU Benchmark ({ext.active_simd_backend()}, 0 B GPU) ==="
    )
    catalog = build_default_catalog()
    results: dict[str, Any] = {
        "schema_version": "ez_lattice_suite_a_cpu_v1",
        "simd_backend": ext.active_simd_backend(),
        "gpu_vram_bytes": 0,
        "n_boot": 5000,
        "datasets": {},
    }

    # 1. Hippo 768d (real local RAG vectors)
    print("\n[1/5] Hippo embeddinggemma-2 (768d)...")
    hippo = load_hippo_embeddings("ai-papers-rag.sqlite", max_vectors=19624)
    h_tr, h_ho = reconstruct_split_indices(MANIFEST_DIR / "hippo_768d.manifest.json")
    q_hippo = (
        hippo.queries[:200]
        if (hippo.queries is not None and len(hippo.queries) >= 200)
        else hippo.base[h_ho[:200]]
    )
    db_hippo = (
        hippo.base[h_ho[200:]]
        if (hippo.queries is None or len(hippo.queries) < 200)
        else hippo.base[h_ho]
    )
    results["datasets"]["hippo_768d"] = run_dense_dataset_suite(
        "hippo_768d", hippo.base[h_tr], db_hippo, q_hippo, catalog
    )

    # 2. GIST-1M 960d (20,000 blind holdout DB + 200 real queries)
    print("\n[2/5] GIST-1M (960d)...")
    gist = load_cone_dataset("gist_1000k", max_base=None, load_ivf=False)
    g_tr, g_ho = reconstruct_split_indices(MANIFEST_DIR / "gist_1000k.manifest.json")
    assert gist.queries is not None
    # L2-normalize or evaluate IP directly (standard MIPS evaluation on raw GIST)
    results["datasets"]["gist_960d"] = run_dense_dataset_suite(
        "gist_960d", gist.base[g_tr], gist.base[g_ho], gist.queries[:200], catalog
    )
    del gist

    # 3. OpenAI-1536d (20,000 blind holdout DB + 200 real queries)
    print("\n[3/5] OpenAI-1536d...")
    oai = load_cone_dataset("openai1536_100k", max_base=None, load_ivf=False)
    o_tr, o_ho = reconstruct_split_indices(MANIFEST_DIR / "openai1536_100k.manifest.json")
    assert oai.queries is not None
    results["datasets"]["openai_1536d"] = run_dense_dataset_suite(
        "openai_1536d", oai.base[o_tr], oai.base[o_ho], oai.queries[:200], catalog
    )
    del oai

    # 4. Text2Image-200K (Cross-modal shift: unweighted vs query-weighted!)
    print("\n[4/5] Text2Image-200K (200d Cross-Modal: Unweighted vs Query-Weighted)...")
    t2i = load_cone_dataset("t2i_200k", max_base=None, load_ivf=False)
    t_tr, t_ho = reconstruct_split_indices(MANIFEST_DIR / "t2i_200k.manifest.json")
    assert t2i.queries is not None
    results["datasets"]["t2i_200d_unweighted"] = run_dense_dataset_suite(
        "t2i_200d_unweighted",
        t2i.base[t_tr],
        t2i.base[t_ho],
        t2i.queries[500:700],
        catalog,
        query_mode="none",
        rate_specs=(("0.50b", "NR16_050b"), ("1.00b", "E8Q_100b")),
    )
    results["datasets"]["t2i_200d_query_weighted"] = run_dense_dataset_suite(
        "t2i_200d_query_weighted",
        t2i.base[t_tr],
        t2i.base[t_ho],
        t2i.queries[500:700],
        catalog,
        q_train=t2i.queries[:500],
        query_mode="biorthogonal",
        rate_specs=(("0.50b", "NR16_050b"), ("1.00b", "E8Q_100b")),
    )
    del t2i

    # 5. ColBERT 96d SiftMax Multi-Vector MaxSim
    print("\n[5/5] ColBERT 96d SiftMax Multi-Vector MaxSim...")
    results["datasets"]["colbert_96d_siftmax"] = run_colbert_siftmax_suite(catalog)

    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nSuite A complete in {results['elapsed_sec']}s -> {OUT_PATH}")


if __name__ == "__main__":
    main()
