"""CPU-only unit tests for EZ-Lattice v2.0 (bijective NV-E8, Tikhonov W_O folding, UE5M3, paged KV)."""

from __future__ import annotations

import numpy as np

from ez_lattice.kv_v2 import (
    compute_gqa_wo_metric,
    compute_v2_kv_bytes_per_tok,
    decode_nv_e8_u16_np,
    decode_ue5m3_scale_np,
    encode_nv_e8_u16_np,
    encode_ue5m3_scale_np,
    fit_value_fold_basis,
    quantize_band_nv_e8_np,
    verify_v2_cpu_invariants,
)


def test_nv_e8_bijection_and_tikhonov_invariants() -> None:
    res = verify_v2_cpu_invariants()
    assert res["nv_e8_exhaustive_unique"] == 65536
    assert res["nv_e8_100k_mismatches"] == 0
    assert res["tikhonov_inv_max_err"] < 1e-11
    assert res["tikhonov_max_gain_ratio"] <= 1.0 + 1e-12
    assert res["ue5m3_max_rel_err"] < 0.065


def test_gqa_offline_fold_exactness() -> None:
    rng = np.random.default_rng(7)
    d_model, n_q, n_kv, hd = 64, 8, 2, 16
    gqa = n_q // n_kv
    wo = rng.standard_normal((d_model, n_q * hd))
    wv = rng.standard_normal((n_kv * hd, d_model))
    x = rng.standard_normal((32, d_model))  # 32 tokens
    alpha = rng.dirichlet(np.ones(32), size=gqa)  # attention weights per Q-head in group

    for hi in range(n_kv):
        wv_h = wv[hi * hd : (hi + 1) * hd]
        v_tokens = x @ wv_h.T  # (32, hd)
        cov_v = (v_tokens.T @ v_tokens) / 32.0
        g_mat = compute_gqa_wo_metric(wo, hi, gqa, hd)
        fb = fit_value_fold_basis(cov_v, g_mat, mode="tikhonov_metric", lam_rel=0.05, band_widths=(8, 8))

        wv_fold = fb.a_fold @ wv_h
        z_tokens = x @ wv_fold.T  # (32, hd)

        for g in range(gqa):
            qh = hi * gqa + g
            wo_q = wo[:, qh * hd : (qh + 1) * hd]
            wo_q_fold = wo_q @ fb.a_inv
            y_ref = wo_q @ (alpha[g] @ v_tokens)
            y_fold = wo_q_fold @ (alpha[g] @ z_tokens)
            assert np.max(np.abs(y_ref - y_fold)) < 1e-10


def test_nv_e8_scale_modes_and_byte_accounting() -> None:
    rng = np.random.default_rng(42)
    x = rng.standard_normal((128, 128)).astype(np.float32)
    for mode in ("fp16", "ue5m3", "page16_fp16"):
        codes, scales, xhat = quantize_band_nv_e8_np(x, scale_mode=mode)
        assert codes.shape == (128, 16)
        assert codes.dtype == np.uint16
        assert scales.shape == (128, 1)
        sqnr = 10.0 * np.log10(float(np.mean(x**2) / np.mean((x - xhat) ** 2)))
        assert sqnr > 9.5, f"Mode {mode} SQNR unexpectedly low: {sqnr:.3f} dB"
        # Bit-exact decode verification
        pts_dec = decode_nv_e8_u16_np(codes.reshape(-1)).reshape(128, 128)
        assert np.max(np.abs(pts_dec * scales - xhat)) == 0.0

    # Check exact byte accounting under k2v2 budgets
    b_fp16 = compute_v2_kv_bytes_per_tok(128, 16, 4, 48, 32, 0, 16, 4, 80, 32, scale_mode="fp16")
    b_ue5 = compute_v2_kv_bytes_per_tok(128, 16, 4, 48, 32, 0, 16, 4, 80, 32, scale_mode="ue5m3")
    b_p16 = compute_v2_kv_bytes_per_tok(
        128, 16, 4, 48, 32, 0, 16, 4, 80, 32, scale_mode="page16_fp16"
    )
    assert b_p16["total_bytes_per_tok_head"] < b_ue5["total_bytes_per_tok_head"]
    assert b_ue5["total_bytes_per_tok_head"] < b_fp16["total_bytes_per_tok_head"]
    assert b_fp16["total_bytes_per_tok_head"] > 68.0
    assert b_ue5["total_bytes_per_tok_head"] < 63.0
    assert b_p16["total_bytes_per_tok_head"] < 58.0


def test_ue5m3_zero_and_edges() -> None:
    vals = np.array([0.0, 1e-12, 1e-4, 1.0, 42.5, 5000.0, 1e9], dtype=np.float32)
    c = encode_ue5m3_scale_np(vals)
    d = decode_ue5m3_scale_np(c)
    assert d[0] == 0.0
    assert np.all(np.isfinite(d))
    assert np.all(d >= 0.0)
    # 1.0 is an exact power of 2 -> 0 error!
    assert abs(float(d[3]) - 1.0) == 0.0
    # Encode/decode NV-E8 empty-edge zero vector stays finite & exact
    z = np.zeros((4, 8), dtype=np.float32)
    cz, pz = encode_nv_e8_u16_np(z)
    assert np.max(np.abs(pz - decode_nv_e8_u16_np(cz))) == 0.0
