#!/usr/bin/env python3
"""Phase 0 Metadata-Exact Spectral Falsification Suite (Strictly CPU-Only, 0 B GPU).

Runs AFTER blind holdout manifests are sealed in `results/holdout_manifests/`.
Measures ACTUAL end-to-end quantized blind-holdout MSE/SQNR (100% metadata included:
payload + per-block adaptive beta + per-band float16 scale + OOD flags) across:
  1. GIST-1M (960d global + IVF-1024 residual)
  2. OpenAI-1536d (1536d global + IVF-256 residual)
  3. Hippo embeddinggemma-2 (768d global + IVF-64 residual)
  4. Text2Image-200K (200d unweighted global + query-weighted cross-modal!)
  5. ColBERT / MaxSim real multi-vector tokens (96d CMX8 + 128d token projection)
  6. Qwen2.5-1.5B live CPU forward pass KV cache (head_dim=128, Pre-RoPE K, Post-RoPE K, V)
  7. Mandatory Blind Negative Controls: Isotropic N(0, I) at 768d and 128d (must be <= +0.05 dB!)
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

# Mechanical Wall #1: strictly 0 B GPU during Phase 0!
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch
from scripts.seal_holdouts import (
    MANIFEST_DIR,
    reconstruct_split_indices,
    seal_all_manifests,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

from ez_lattice.datasets import (
    compute_ivf_residuals,
    load_cold_maxsim_docs,
    load_cone_dataset,
    load_hippo_embeddings,
)
from ez_lattice.lattices import (
    build_default_catalog,
    calibrate_gaussian_palette,
    quantize_band_exact,
    verify_algebraic_invariants,
)
from ez_lattice.planner import (
    build_fused_transform,
    fit_spectral_basis,
    get_palette_for_dim,
    orthogonal_band_equalizer,
    plan_ez_lattice_schedule,
    quantize_with_schedule,
    reconstruct_to_ambient,
    select_cv_safe_schedule,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = REPO_ROOT / "results" / "phase0_falsification.json"


def sqnr_db(x_true: np.ndarray, x_hat: np.ndarray) -> tuple[float, float]:
    """Return (mse, sqnr_db) between ground-truth and reconstructed arrays."""
    mse = float(np.mean(np.sum((x_true - x_hat) ** 2, axis=1)))
    sig = float(np.mean(np.sum(x_true * x_true, axis=1)))
    db = float(10.0 * math.log10(max(sig, 1e-18) / max(mse, 1e-18)))
    return mse, db


def eval_isotropic_baseline(
    x_holdout: np.ndarray,
    codec_name: str,
    catalog: dict[str, Any],
    seed: int = 777,
    q_holdout: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate uniform-rate isotropic random-rotated algebraic lattice baseline."""
    d = x_holdout.shape[1]
    rng = np.random.default_rng(seed)
    # Deterministic Haar-random orthogonal rotation (standard RaBitQ/TurboQuant/E8-KV rotation)
    g = rng.standard_normal((d, d))
    q_mat, r_mat = np.linalg.qr(g)
    q_mat *= np.sign(np.diag(r_mat))[None, :]
    h_iso = q_mat.T  # Orthogonal rotation

    x64 = x_holdout.astype(np.float64)
    z = x64 @ h_iso.T
    z_hat = quantize_band_exact(z, codec_name)
    x_hat = z_hat @ h_iso

    spec = catalog[codec_name]
    n_blk = d // spec.block_dim
    total_bits = n_blk * spec.total_bits_per_block + spec.band_meta_bits
    mse, db = sqnr_db(x64, x_hat)

    out: dict[str, Any] = {
        "codec": codec_name,
        "total_bits_per_vec": int(total_bits),
        "total_bytes_per_vec": int((total_bits + 7) // 8),
        "effective_bpd": float(total_bits / d),
        "mse": mse,
        "sqnr_db": db,
    }
    if q_holdout is not None:
        qh = q_holdout.astype(np.float64)
        # Measure query-weighted IP MSE: E[(q^T (x - xhat))^2] / E[(q^T x)^2]
        true_ip = qh @ x64.T
        hat_ip = qh @ x_hat.T
        ip_mse = float(np.mean((true_ip - hat_ip) ** 2))
        ip_sig = float(np.mean(true_ip**2))
        out["ip_mse"] = ip_mse
        out["ip_sqnr_db"] = float(10.0 * math.log10(max(ip_sig, 1e-18) / max(ip_mse, 1e-18)))
    return out


def eval_ez_lattice_pair(
    name: str,
    x_train: np.ndarray,
    x_holdout: np.ndarray,
    iso_codecs: dict[str, str],
    catalog: dict[str, Any],
    q_train: np.ndarray | None = None,
    q_holdout: np.ndarray | None = None,
    query_mode: str = "none",
    allow_drop: bool = True,
    use_cv_gate: bool = True,
    max_eval_holdout: int = 2048,
) -> dict[str, Any]:
    """Fit EZ-Lattice strictly on x_train, evaluate on blind x_holdout at exact matched bytes."""
    d = x_train.shape[1]
    palette, top_codecs = get_palette_for_dim(d, catalog)
    basis_ref = fit_spectral_basis(x_train, q_train=q_train, query_mode=query_mode, center=False)
    raw_ev = np.asarray(basis_ref["raw_eigvals"], dtype=np.float64)
    shrink_alpha = float(basis_ref["shrinkage_alpha"])
    eff_r = float(basis_ref["eff_rank"])
    top16_var = float(np.sum(raw_ev[:16]) / max(float(np.sum(raw_ev)), 1e-18))

    xh = x_holdout[:max_eval_holdout].astype(np.float64)
    qh = q_holdout[: min(256, len(q_holdout))].astype(np.float64) if q_holdout is not None else None

    rates_report: dict[str, Any] = {}
    for rate_label, iso_codec in iso_codecs.items():
        # 1. Exact baseline at its EXACT metadata-inclusive total bit count!
        iso_res = eval_isotropic_baseline(xh, iso_codec, catalog, seed=777, q_holdout=qh)
        exact_target_bits = int(iso_res["total_bits_per_vec"])

        # 2. Plan EZ-Lattice schedule strictly <= exact_target_bits (Wall #2!)
        cv_fallback = False
        if use_cv_gate:
            basis, sched, cv_fallback = select_cv_safe_schedule(
                x_train=x_train,
                target_total_bits=exact_target_bits,
                palette=palette,
                top_codecs=top_codecs,
                iso_fallback_codec=catalog[iso_codec],
                q_train=q_train,
                query_mode=query_mode,
                allow_drop=allow_drop,
            )
        else:
            basis = basis_ref
            sched = plan_ez_lattice_schedule(
                weights=np.asarray(basis["weights"], dtype=np.float64),
                target_total_bits=exact_target_bits,
                palette=palette,
                top_r_options=(0, 4, 8, 16),
                top_codecs=top_codecs,
                allow_drop=allow_drop,
                ood_guard_bits=0,
                shrinkage_alpha=shrink_alpha,
            )
        if sched.total_bits_per_vec > exact_target_bits:
            raise RuntimeError(
                f"Budget violation: {sched.total_bits_per_vec} > {exact_target_bits}"
            )

        u_x = np.asarray(basis["U_x"], dtype=np.float64)
        u_q = np.asarray(basis["U_q"], dtype=np.float64)
        u_x_inv = np.asarray(basis["U_x_inv"], dtype=np.float64)
        p_ez_x, p_ez_q, u_tail_x = build_fused_transform(u_x, u_q, sched)
        z_hat, _tail_norms, _ood = quantize_with_schedule(xh, p_ez_x, sched, u_tail_x=u_tail_x)
        x_rec = reconstruct_to_ambient(z_hat, p_ez_x, u_x, u_x_inv, sched)
        ez_mse, ez_db = sqnr_db(xh, x_rec)
        gain_db = ez_db - float(iso_res["sqnr_db"])
        mse_cut_pct = 100.0 * (1.0 - ez_mse / max(float(iso_res["mse"]), 1e-18))

        entry: dict[str, Any] = {
            "iso_baseline": iso_res,
            "ez_lattice": {
                "schedule": sched.summary_str(),
                "cv_fallback_to_uniform": cv_fallback,
                "bands": [
                    {
                        "start": b.start_dim,
                        "end": b.end_dim,
                        "width": b.width,
                        "codec": b.codec.name,
                    }
                    for b in sched.bands
                ],
                "payload_bits_per_vec": sched.payload_bits_per_vec,
                "metadata_bits_per_vec": sched.metadata_bits_per_vec,
                "total_bits_per_vec": sched.total_bits_per_vec,
                "total_bytes_per_vec": sched.total_bytes_per_vec,
                "effective_bpd": sched.effective_bpd,
                "predicted_sqnr_db": sched.predicted_sqnr_db,
                "mse": ez_mse,
                "sqnr_db": ez_db,
            },
            "gain_db": gain_db,
            "mse_cut_pct": mse_cut_pct,
        }
        if qh is not None:
            # Evaluate query-weighted IP directly in fused P_EZ space!
            true_ip = qh @ xh.T
            q_rot = qh @ p_ez_q.T
            hat_ip = q_rot @ z_hat.T
            ip_mse = float(np.mean((true_ip - hat_ip) ** 2))
            ip_sig = float(np.mean(true_ip**2))
            ip_db = float(10.0 * math.log10(max(ip_sig, 1e-18) / max(ip_mse, 1e-18)))
            entry["ez_lattice"]["ip_mse"] = ip_mse
            entry["ez_lattice"]["ip_sqnr_db"] = ip_db
            entry["ip_gain_db"] = ip_db - float(iso_res["ip_sqnr_db"])
            entry["ip_mse_cut_pct"] = 100.0 * (1.0 - ip_mse / max(float(iso_res["ip_mse"]), 1e-18))
        rates_report[rate_label] = entry

    return {
        "name": name,
        "dim": d,
        "n_train": int(x_train.shape[0]),
        "n_holdout_eval": int(xh.shape[0]),
        "query_mode": query_mode,
        "eff_rank": eff_r,
        "eff_rank_ratio": eff_r / d,
        "top16_var_frac": top16_var,
        "ledoit_wolf_alpha": shrink_alpha,
        "rates": rates_report,
    }


def extract_qwen15b_kv_cpu(
    n_train_seqs: int = 8,
    n_holdout_seqs: int = 4,
    seq_len: int = 256,
    skip_sink_tokens: int = 4,
) -> dict[str, dict[str, np.ndarray]]:
    """Run strictly CPU-only (0 B GPU) Qwen2.5-1.5B forward passes on diverse,
    non-repeating, strictly disjoint WikiText-2 train vs. test passages to extract
    real Pre-RoPE K, Post-RoPE K, Post-RoPE Q, and V tensors across depth
    (layers 0, 7, 14, 21, 27), skipping initial sink tokens (`pos < skip_sink_tokens`)
    so headline metrics reflect genuine non-sink sequence tokens.
    """
    from datasets import load_dataset

    ds = load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1", download_mode="reuse_cache_if_exists"
    )
    train_corpus = "\n".join(x for x in ds["train"]["text"] if len(x.strip()) > 60)
    test_corpus = "\n".join(x for x in ds["test"]["text"] if len(x.strip()) > 60)

    model_id = "Qwen/Qwen2.5-1.5B"
    tok: Any = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model: Any = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float32,
        device_map="cpu",
        local_files_only=True,
        use_kernels=False,
    )
    model.eval()

    train_ids_all = tok(train_corpus[:120_000], return_tensors="pt", add_special_tokens=False)[
        "input_ids"
    ][0]
    test_ids_all = tok(test_corpus[:80_000], return_tensors="pt", add_special_tokens=False)[
        "input_ids"
    ][0]

    train_seqs = [
        train_ids_all[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n_train_seqs)
    ]
    test_seqs = [
        test_ids_all[i * seq_len : (i + 1) * seq_len].unsqueeze(0) for i in range(n_holdout_seqs)
    ]

    target_layers = (0, 7, 14, 21, 27)
    head_dim = int(model.config.hidden_size // model.config.num_attention_heads)
    n_kv_heads = int(model.config.num_key_value_heads)
    n_q_heads = int(model.config.num_attention_heads)
    gqa_group = n_q_heads // n_kv_heads

    rotary = model.model.rotary_emb
    pos_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    cos, sin = rotary(torch.zeros((1, seq_len, head_dim)), pos_ids)
    cos_np = cos[0].detach().cpu().numpy().astype(np.float32)
    sin_np = sin[0].detach().cpu().numpy().astype(np.float32)

    def _apply_rope_q(q_raw: np.ndarray) -> np.ndarray:
        # q_raw: (S, gqa_group, head_dim)
        half = head_dim // 2
        x1, x2 = q_raw[..., :half], q_raw[..., half:]
        rot = np.concatenate([-x2, x1], axis=-1)
        c = cos_np[: q_raw.shape[0], None, :]
        sn = sin_np[: q_raw.shape[0], None, :]
        return (q_raw * c + rot * sn)[skip_sink_tokens:].reshape(-1, head_dim)

    def _run_split(seqs: list[torch.Tensor]) -> dict[str, dict[str, np.ndarray]]:
        cap: dict[str, dict[str, list[np.ndarray]]] = {
            f"L{li}": {"q_post": [], "k_pre": [], "k_post": [], "v": []} for li in target_layers
        }
        handles = []
        for li in target_layers:
            attn = model.model.layers[li].self_attn

            def _mk_k(lk: str):
                def _h(_m, _i, out):
                    t = out.detach().cpu().numpy()[0].reshape(-1, n_kv_heads, head_dim)
                    cap[lk]["k_pre"].append(t[skip_sink_tokens:, 0, :].astype(np.float32))

                return _h

            def _mk_v(lk: str):
                def _h(_m, _i, out):
                    t = out.detach().cpu().numpy()[0].reshape(-1, n_kv_heads, head_dim)
                    cap[lk]["v"].append(t[skip_sink_tokens:, 0, :].astype(np.float32))

                return _h

            def _mk_q(lk: str):
                def _h(_m, _i, out):
                    t = out.detach().cpu().numpy()[0].reshape(-1, n_q_heads, head_dim)
                    cap[lk]["q_post"].append(_apply_rope_q(t[:, :gqa_group, :].astype(np.float32)))

                return _h

            handles.append(attn.k_proj.register_forward_hook(_mk_k(f"L{li}")))
            handles.append(attn.v_proj.register_forward_hook(_mk_v(f"L{li}")))
            handles.append(attn.q_proj.register_forward_hook(_mk_q(f"L{li}")))

        with torch.no_grad():
            for ids in seqs:
                out = model(input_ids=ids, use_cache=True)
                pkv = out.past_key_values
                for li in target_layers:
                    if hasattr(pkv, "layers"):
                        kp = pkv.layers[li].keys[0, 0].detach().cpu().numpy().astype(np.float32)
                    else:
                        kp = pkv[li][0][0, 0].detach().cpu().numpy().astype(np.float32)
                    cap[f"L{li}"]["k_post"].append(kp[skip_sink_tokens:])

        for h in handles:
            h.remove()
        return {lk: {k: np.vstack(v) for k, v in d.items()} for lk, d in cap.items()}

    tr_split = _run_split(train_seqs)
    ho_split = _run_split(test_seqs)
    result: dict[str, dict[str, np.ndarray]] = {}
    for li in target_layers:
        lk = f"L{li}"
        result[lk] = {
            "k_pre_train": tr_split[lk]["k_pre"],
            "k_pre_holdout": ho_split[lk]["k_pre"],
            "k_post_train": tr_split[lk]["k_post"],
            "k_post_holdout": ho_split[lk]["k_post"],
            "v_train": tr_split[lk]["v"],
            "v_holdout": ho_split[lk]["v"],
            "q_post_train": tr_split[lk]["q_post"],
            "q_post_holdout": ho_split[lk]["q_post"],
        }
    return result


def main() -> None:
    t0 = time.perf_counter()
    print("=== EZ-Lattice Phase 0 Metadata-Exact Spectral Falsification (0 B GPU) ===")
    if torch.cuda.is_available():
        raise RuntimeError("Mechanical Wall #1 violated: CUDA is visible during Phase 0!")

    # 1. Seal blind holdout manifests BEFORE any SVD/DP fitting
    if not (MANIFEST_DIR / "INDEX.json").exists():
        seal_all_manifests()

    # 2. Verify algebraic invariants & empirically calibrate Gaussian palette
    alg_inv = verify_algebraic_invariants()
    if not all(alg_inv.values()):
        raise RuntimeError(f"Algebraic invariant failure: {alg_inv}")
    calibrated_psi = calibrate_gaussian_palette(n_blocks=2048, seed=20261215, include_leech_nv=True)
    catalog = build_default_catalog(calibrated_psi)

    # Check exact orthogonality of our band equalizers
    for w in (8, 16, 24, 48, 96, 128):
        h = orthogonal_band_equalizer(w)
        err = float(np.max(np.abs(h.T @ h - np.eye(w))))
        if err > 1e-11:
            raise RuntimeError(f"Non-orthogonal band equalizer at width {w}: err={err}")

    report: dict[str, Any] = {
        "schema_version": "ez_lattice_phase0_v1",
        "gpu_vram_bytes": 0,
        "algebraic_invariants": alg_inv,
        "calibrated_gaussian_psi": calibrated_psi,
        "datasets": {},
        "kv_qwen15b": {},
        "gates": {},
    }

    # --- A. Mandatory Negative Controls: Blind Isotropic N(0, I) 768d & 128d ---
    print("\n[1/7] Blind Negative Controls: Isotropic N(0, I) 768d & 128d...")
    for nc_name, dim, iso_map in [
        ("neg_control_iso_768d", 768, {"1.0b": "TwoGolay_100b", "2.0b": "NV_Leech24_200b"}),
        ("neg_control_iso_128d", 128, {"1.0b": "E8Q_100b", "2.0b": "NV_BW16_200b"}),
    ]:
        tr_idx, ho_idx = reconstruct_split_indices(MANIFEST_DIR / f"{nc_name}.manifest.json")
        rng = np.random.default_rng(9000 + dim)
        x_all = rng.standard_normal((16_000, dim)).astype(np.float32)
        res = eval_ez_lattice_pair(
            nc_name,
            x_all[tr_idx],
            x_all[ho_idx],
            iso_codecs=iso_map,
            catalog=catalog,
            max_eval_holdout=1024,
        )
        report["datasets"][nc_name] = res
        for rl, rv in res["rates"].items():
            print(
                f"  {nc_name} [{rl}]: alpha_LW={res['ledoit_wolf_alpha']:.3f} | "
                f"iso={rv['iso_baseline']['sqnr_db']:.2f} dB vs EZ={rv['ez_lattice']['sqnr_db']:.2f} dB "
                f"(delta={rv['gain_db']:+.3f} dB) | {rv['ez_lattice']['schedule']}"
            )

    # --- B. Hippo embeddinggemma-2 (768d Global & IVF-64 Residual) ---
    print("\n[2/7] Hippo embeddinggemma-2 (768d Global + IVF-64 Residual)...")
    hippo = load_hippo_embeddings("ai-papers-rag.sqlite", max_vectors=19624)
    h_tr, h_ho = reconstruct_split_indices(MANIFEST_DIR / "hippo_768d.manifest.json")
    iso768 = {"1.0b": "TwoGolay_100b", "2.0b": "NV_Leech24_200b"}
    res_hg = eval_ez_lattice_pair(
        "hippo_768d_global",
        hippo.base[h_tr],
        hippo.base[h_ho],
        iso768,
        catalog,
        max_eval_holdout=512,
    )
    report["datasets"]["hippo_768d_global"] = res_hg
    h_res, _hc, _ha = compute_ivf_residuals(hippo.base, None, None, n_clusters=64)
    res_hr = eval_ez_lattice_pair(
        "hippo_768d_ivf64", h_res[h_tr], h_res[h_ho], iso768, catalog, max_eval_holdout=512
    )
    report["datasets"]["hippo_768d_ivf64"] = res_hr
    for r in (res_hg, res_hr):
        r1 = r["rates"]["1.0b"]
        r2 = r["rates"]["2.0b"]
        print(
            f"  {r['name']}: effR={r['eff_rank']:.1f}/{r['dim']} ({r['eff_rank_ratio']:.2f}) | "
            f"1.0b: {r1['gain_db']:+.2f} dB ({r1['mse_cut_pct']:+.1f}% MSE) | "
            f"2.0b: {r2['gain_db']:+.2f} dB ({r2['mse_cut_pct']:+.1f}% MSE)"
        )

    # --- C. GIST-1M (960d Global & IVF-1024 Residual) ---
    print("\n[3/7] GIST-1M (960d Global + IVF-1024 Residual)...")
    gist = load_cone_dataset("gist_1000k", max_base=None, load_ivf=True)
    g_tr, g_ho = reconstruct_split_indices(MANIFEST_DIR / "gist_1000k.manifest.json")
    iso960 = {"1.0b": "TwoGolay_100b", "2.0b": "NV_Leech24_200b"}
    res_gg = eval_ez_lattice_pair(
        "gist_960d_global",
        gist.base[g_tr],
        gist.base[g_ho],
        iso960,
        catalog,
        q_holdout=gist.queries,
        max_eval_holdout=512,
    )
    report["datasets"]["gist_960d_global"] = res_gg
    assert gist.centroids is not None
    assert gist.assign is not None
    g_tr_res = gist.base[g_tr] - gist.centroids[gist.assign[g_tr]]
    g_ho_res = gist.base[g_ho] - gist.centroids[gist.assign[g_ho]]
    res_gr = eval_ez_lattice_pair(
        "gist_960d_ivf1024", g_tr_res, g_ho_res, iso960, catalog, max_eval_holdout=512
    )
    report["datasets"]["gist_960d_ivf1024"] = res_gr
    for r in (res_gg, res_gr):
        r1 = r["rates"]["1.0b"]
        r2 = r["rates"]["2.0b"]
        print(
            f"  {r['name']}: effR={r['eff_rank']:.1f}/{r['dim']} ({r['eff_rank_ratio']:.2f}) | "
            f"1.0b: {r1['gain_db']:+.2f} dB ({r1['mse_cut_pct']:+.1f}% MSE) | "
            f"2.0b: {r2['gain_db']:+.2f} dB ({r2['mse_cut_pct']:+.1f}% MSE)"
        )
    del gist, g_tr_res, g_ho_res

    # --- D. OpenAI-1536d (1536d Global & IVF-256 Residual) ---
    print("\n[4/7] OpenAI-1536d (1536d Global + IVF-256 Residual)...")
    oai = load_cone_dataset("openai1536_100k", max_base=None, load_ivf=True)
    o_tr, o_ho = reconstruct_split_indices(MANIFEST_DIR / "openai1536_100k.manifest.json")
    iso1536 = {"1.0b": "TwoGolay_100b", "2.0b": "NV_Leech24_200b"}
    res_og = eval_ez_lattice_pair(
        "openai_1536d_global",
        oai.base[o_tr],
        oai.base[o_ho],
        iso1536,
        catalog,
        q_holdout=oai.queries,
        max_eval_holdout=512,
    )
    report["datasets"]["openai_1536d_global"] = res_og
    assert oai.centroids is not None
    assert oai.assign is not None
    o_tr_res = oai.base[o_tr] - oai.centroids[oai.assign[o_tr]]
    o_ho_res = oai.base[o_ho] - oai.centroids[oai.assign[o_ho]]
    res_or = eval_ez_lattice_pair(
        "openai_1536d_ivf256", o_tr_res, o_ho_res, iso1536, catalog, max_eval_holdout=512
    )
    report["datasets"]["openai_1536d_ivf256"] = res_or
    for r in (res_og, res_or):
        r1 = r["rates"]["1.0b"]
        r2 = r["rates"]["2.0b"]
        print(
            f"  {r['name']}: effR={r['eff_rank']:.1f}/{r['dim']} ({r['eff_rank_ratio']:.2f}) | "
            f"1.0b: {r1['gain_db']:+.2f} dB ({r1['mse_cut_pct']:+.1f}% MSE) | "
            f"2.0b: {r2['gain_db']:+.2f} dB ({r2['mse_cut_pct']:+.1f}% MSE)"
        )
    del oai, o_tr_res, o_ho_res

    # --- E. Text2Image-200K (Unweighted vs Query-Weighted Cross-Modal!) ---
    print("\n[5/7] Text2Image-200K (200d Unweighted vs. Query-Weighted Cross-Modal)...")
    t2i = load_cone_dataset("t2i_200k", max_base=None, load_ivf=True)
    t_tr, t_ho = reconstruct_split_indices(MANIFEST_DIR / "t2i_200k.manifest.json")
    assert t2i.queries is not None
    q_tr_t2i = t2i.queries[:500]
    q_ho_t2i = t2i.queries[500:]
    iso200 = {"1.0b": "E8Q_100b", "2.0b": "NV_E8_200b"}
    res_tg = eval_ez_lattice_pair(
        "t2i_200d_unweighted",
        t2i.base[t_tr],
        t2i.base[t_ho],
        iso200,
        catalog,
        q_holdout=q_ho_t2i,
        query_mode="none",
        max_eval_holdout=1024,
    )
    res_tq = eval_ez_lattice_pair(
        "t2i_200d_query_weighted",
        t2i.base[t_tr],
        t2i.base[t_ho],
        iso200,
        catalog,
        q_train=q_tr_t2i,
        q_holdout=q_ho_t2i,
        query_mode="biorthogonal",
        max_eval_holdout=1024,
    )
    report["datasets"]["t2i_200d_unweighted"] = res_tg
    report["datasets"]["t2i_200d_query_weighted"] = res_tq
    print(
        f"  t2i_200d_unweighted:     effR={res_tg['eff_rank']:.1f}/200 | "
        f"1.0b MSE gain={res_tg['rates']['1.0b']['gain_db']:+.2f} dB, IP gain={res_tg['rates']['1.0b']['ip_gain_db']:+.2f} dB"
    )
    print(
        f"  t2i_200d_query_weighted: effR={res_tq['eff_rank']:.1f}/200 | "
        f"1.0b IP gain={res_tq['rates']['1.0b']['ip_gain_db']:+.2f} dB "
        f"({res_tq['rates']['1.0b']['ip_mse_cut_pct']:+.1f}% IP-MSE cut)"
    )
    del t2i

    # --- F. Real ColBERT / MaxSim Multi-Vector Tokens (96d CMX8) ---
    print("\n[6/7] Real ColBERT / MaxSim Token Embeddings (96d answerai-colbert-small-v1)...")
    cb_docs = load_cold_maxsim_docs("cold_maxsim_ai-papers-rag.bin", max_docs=1000)
    c_tr, c_ho = reconstruct_split_indices(MANIFEST_DIR / "colbert_maxsim.manifest.json")
    cb_x_tr = np.vstack([cb_docs.doc_tokens[int(i)] for i in c_tr])
    cb_x_ho = np.vstack([cb_docs.doc_tokens[int(i)] for i in c_ho])
    iso96 = {"1.0b": "TwoGolay_100b", "2.0b": "NV_Leech24_200b"}
    res_cb = eval_ez_lattice_pair(
        "colbert_96d_tokens", cb_x_tr, cb_x_ho, iso96, catalog, max_eval_holdout=2048
    )
    report["datasets"]["colbert_96d_tokens"] = res_cb
    print(
        f"  colbert_96d_tokens: effR={res_cb['eff_rank']:.1f}/96 ({res_cb['eff_rank_ratio']:.2f}) | "
        f"1.0b: {res_cb['rates']['1.0b']['gain_db']:+.2f} dB | "
        f"2.0b: {res_cb['rates']['2.0b']['gain_db']:+.2f} dB"
    )

    # --- G. Live Qwen2.5-1.5B (head_dim=128) CPU Forward Pass KV Cache ---
    print("\n[7/7] Live Qwen2.5-1.5B (head_dim=128, CPU 0 B GPU, diverse WikiText-2) KV Spectra...")
    kv_data = extract_qwen15b_kv_cpu(
        n_train_seqs=8, n_holdout_seqs=4, seq_len=256, skip_sink_tokens=4
    )
    iso128 = {"1.0b": "E8Q_100b", "2.0b": "NV_BW16_200b"}
    kv_gains_post_k: list[float] = []
    kv_gains_v: list[float] = []
    for lk, td in kv_data.items():
        r_kpre = eval_ez_lattice_pair(
            f"qwen15b_{lk}_k_pre", td["k_pre_train"], td["k_pre_holdout"], iso128, catalog
        )
        r_kpost = eval_ez_lattice_pair(
            f"qwen15b_{lk}_k_post",
            td["k_post_train"],
            td["k_post_holdout"],
            iso128,
            catalog,
            q_holdout=td["q_post_holdout"],
        )
        r_kpost_qw = eval_ez_lattice_pair(
            f"qwen15b_{lk}_k_post_qw",
            td["k_post_train"],
            td["k_post_holdout"],
            iso128,
            catalog,
            q_train=td["q_post_train"],
            q_holdout=td["q_post_holdout"],
            query_mode="biorthogonal",
        )
        r_v = eval_ez_lattice_pair(
            f"qwen15b_{lk}_v",
            td["v_train"],
            td["v_holdout"],
            iso128,
            catalog,
            allow_drop=False,
            use_cv_gate=True,
        )
        report["kv_qwen15b"][lk] = {
            "k_pre": r_kpre,
            "k_post": r_kpost,
            "k_post_query_weighted": r_kpost_qw,
            "v": r_v,
        }
        g_kp = float(r_kpost["rates"]["1.0b"]["gain_db"])
        g_v = float(r_v["rates"]["1.0b"]["gain_db"])
        g_qw = float(r_kpost_qw["rates"]["1.0b"]["ip_gain_db"])
        kv_gains_post_k.append(g_kp)
        kv_gains_v.append(g_v)
        print(
            f"  {lk:3s} | Pre-K: {r_kpre['rates']['1.0b']['gain_db']:+.2f} dB | "
            f"Post-K: {g_kp:+.2f} dB (2b: {r_kpost['rates']['2.0b']['gain_db']:+.2f} dB) | "
            f"V: {g_v:+.2f} dB (2b: {r_v['rates']['2.0b']['gain_db']:+.2f} dB) | "
            f"QW-Post-K IP: {g_qw:+.2f} dB"
        )

    # --- Phase 0 Go/No-Go Mechanical Gate Audit ---
    nc_drifts = [
        float(report["datasets"]["neg_control_iso_768d"]["rates"]["1.0b"]["gain_db"]),
        float(report["datasets"]["neg_control_iso_768d"]["rates"]["2.0b"]["gain_db"]),
        float(report["datasets"]["neg_control_iso_128d"]["rates"]["1.0b"]["gain_db"]),
        float(report["datasets"]["neg_control_iso_128d"]["rates"]["2.0b"]["gain_db"]),
    ]
    max_nc_drift = max(nc_drifts)
    hippo_gain = float(report["datasets"]["hippo_768d_global"]["rates"]["1.0b"]["gain_db"])
    gist_gain = float(report["datasets"]["gist_960d_global"]["rates"]["1.0b"]["gain_db"])
    min_kv_post_k = min(kv_gains_post_k)
    min_kv_v = min(kv_gains_v)

    gates = {
        "neg_control_max_drift_db": max_nc_drift,
        "neg_control_pass_le_005db": max_nc_drift <= 0.05,
        "hippo_1b_gain_db": hippo_gain,
        "gist_1b_gain_db": gist_gain,
        "openai_1b_gain_db": float(
            report["datasets"]["openai_1536d_global"]["rates"]["1.0b"]["gain_db"]
        ),
        "colbert_1b_gain_db": float(
            report["datasets"]["colbert_96d_tokens"]["rates"]["1.0b"]["gain_db"]
        ),
        "kv_post_k_min_1b_gain_db": min_kv_post_k,
        "kv_v_min_1b_gain_db": min_kv_v,
        "kv_v_non_regression_pass": min_kv_v >= -0.10,
        "real_anisotropic_pass_ge_2db": (
            hippo_gain >= 2.0 and gist_gain >= 2.0 and min_kv_post_k >= 2.0 and min_kv_v >= -0.10
        ),
        "all_algebraic_invariants_pass": all(alg_inv.values()),
        "gpu_vram_zero_pass": not torch.cuda.is_available(),
    }
    gates["phase0_go"] = bool(
        gates["neg_control_pass_le_005db"]
        and gates["real_anisotropic_pass_ge_2db"]
        and gates["all_algebraic_invariants_pass"]
        and gates["gpu_vram_zero_pass"]
    )
    report["gates"] = gates
    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n=== PHASE 0 GATE VERDICT ({report['elapsed_sec']}s) ===")
    print(json.dumps(gates, indent=2))
    if not gates["phase0_go"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
