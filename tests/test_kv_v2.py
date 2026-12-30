"""CPU-only unit tests for EZ-Lattice v2.0 (bijective NV-E8, Tikhonov W_O folding, UE5M3, paged KV)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ez_lattice.kv_v2 import (
    C0_NV_E8_F32,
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
from ez_lattice.nvrtc_kv_v2 import GqaDecodeLauncherV2, KVv2ScheduleSpec, QuantAppendLauncherV2
from ez_lattice.planner import orthogonal_band_equalizer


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
        fb = fit_value_fold_basis(
            cov_v, g_mat, mode="tikhonov_metric", lam_rel=0.05, band_widths=(8, 8)
        )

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


def test_kv_v2_schedule_spec_exact_bytes() -> None:
    s128 = KVv2ScheduleSpec(128, 16, 4, 6, 8, 0, scale_mode=1, codec_mode=0, v_apply_fwht=True)
    b128 = s128.exact_bytes()
    assert abs(b128["total_bytes_per_tok_head"] - 64.0) < 1e-9
    assert abs(b128["compression_vs_fp16"] - 8.0) < 1e-9

    s64 = KVv2ScheduleSpec(64, 8, 4, 3, 4, 0, scale_mode=1, codec_mode=0, v_apply_fwht=True)
    b64 = s64.exact_bytes()
    assert abs(b64["total_bytes_per_tok_head"] - 34.0) < 1e-9
    assert abs(b64["compression_vs_fp16"] - (256.0 / 34.0)) < 1e-3

    sg128 = KVv2ScheduleSpec(128, 16, 4, 6, 4, 32, scale_mode=1, codec_mode=0, v_apply_fwht=True)
    bg128 = sg128.exact_bytes(ood_rate=0.005)
    assert bg128["total_bytes_per_tok_head"] < 61.5


def test_nv_e8_packed_int4_exact_range() -> None:
    """Verify all 65,536 NV-E8 codewords pack losslessly into 8 signed 4-bit nibbles (uint32)."""
    all_codes = np.arange(65536, dtype=np.uint16)
    pts = decode_nv_e8_u16_np(all_codes)
    u2 = np.rint(2.0 * (pts + C0_NV_E8_F32[None, :])).astype(np.int32)
    assert int(u2.min()) >= -8
    assert int(u2.max()) <= 7
    packed = np.zeros(65536, dtype=np.uint32)
    for j in range(8):
        packed |= (u2[:, j] & 0xF).astype(np.uint32) << np.uint32(4 * j)
    unpacked = np.empty_like(pts)
    for j in range(8):
        nib = ((packed >> np.uint32(4 * j)) & np.uint32(0xF)).astype(np.int32)
        nib = np.where(nib >= 8, nib - 16, nib)
        unpacked[:, j] = 0.5 * nib.astype(np.float32) - C0_NV_E8_F32[j]
    assert np.array_equal(unpacked, pts)


def test_rope_mean_separation_left_pad_and_fwht_invariance() -> None:
    """Numerically verify Theorems T4e (R_m*mu_k + whole-pair RoPE + left-pad) & T4f (FWHT)."""
    rng = np.random.default_rng(20261216)
    hd = 128
    half = hd // 2
    inv_freq = 1.0 / (1_000_000.0 ** (np.arange(0, hd, 2, dtype=np.float64) / hd))

    def _rot(x: np.ndarray, pos: int) -> np.ndarray:
        th = pos * inv_freq
        c, s = np.cos(th), np.sin(th)
        a, b = x[..., :half], x[..., half:]
        return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)

    q = rng.standard_normal(hd)
    k_pre = rng.standard_normal(hd)
    mu_k = rng.standard_normal(hd)
    t_pos, p_pad = 317, 19

    # Linearity of RoPE mean separation
    assert (
        np.max(np.abs(_rot(k_pre, t_pos) - _rot(mu_k, t_pos) - _rot(k_pre - mu_k, t_pos))) < 1e-12
    )
    # Whole-pair norm invariance
    r_k = _rot(k_pre - mu_k, t_pos)
    pair_norm_pre = (k_pre[:half] - mu_k[:half]) ** 2 + (k_pre[half:] - mu_k[half:]) ** 2
    pair_norm_post = r_k[:half] ** 2 + r_k[half:] ** 2
    assert np.max(np.abs(pair_norm_pre - pair_norm_post)) < 1e-12
    # Exact left-pad shift identity: <q, R_{t-p} mu_k> == <R_{+p} q, R_t mu_k>
    lhs = float(np.dot(q, _rot(mu_k, t_pos - p_pad)))
    rhs = float(np.dot(_rot(q, p_pad), _rot(mu_k, t_pos)))
    assert abs(lhs - rhs) < 1e-12

    # On-chip FWHT Value invariance: H * (sum_t alpha_t * (H * v_t)) == sum_t alpha_t * v_t
    h_fwht = orthogonal_band_equalizer(hd)
    v_toks = rng.standard_normal((32, hd))
    alpha = rng.dirichlet(np.ones(32))
    out_fwht = h_fwht @ (alpha @ (v_toks @ h_fwht.T))
    out_ref = alpha @ v_toks
    assert np.max(np.abs(out_fwht - out_ref)) < 1e-12


def test_prebound_ctypes_launchers_exact_arg_layout() -> None:
    """Verify QuantAppendLauncherV2 & GqaDecodeLauncherV2 match CUDA arg slots with 0 reallocs."""
    import ctypes
    from types import SimpleNamespace

    class _FakeTensor:
        def __init__(self, ptr: int, shape: tuple[int, ...] = (1, 8)) -> None:
            self._ptr = ptr
            self.shape = shape

        def data_ptr(self) -> int:
            return self._ptr

    calls: list[tuple[int, tuple[int, ...], list[int]]] = []

    def _fake_launch(
        fn: ctypes.c_void_p,
        gx: int,
        gy: int,
        gz: int,
        bx: int,
        by: int,
        bz: int,
        smem: int,
        stream: int,
        arr: Any,
        extra: Any,
    ) -> int:
        # Read raw address list from ctypes pointer array
        calls.append(
            (int(fn.value or 0), (gx, gy, gz, bx, by, bz, smem, stream), [int(p or 0) for p in arr])
        )
        return 0

    fake_bridge: Any = SimpleNamespace(
        cuda=SimpleNamespace(cuLaunchKernel=_fake_launch),
        fn_quant_append=ctypes.c_void_p(0x1001),
        fn_reduce_v2=ctypes.c_void_p(0x1002),
        fn_decode_map={(0, 7, 128): ctypes.c_void_p(0x1003)},
        _nv_e8_lut_u32=_FakeTensor(0x9000),
    )
    buf_keys = [
        "k_top_i8",
        "k_top_sc_f16",
        "k_top_sc_u8",
        "k_2b_u16",
        "k_2b_sc_f16",
        "k_2b_sc_u8",
        "k_e8q_u8",
        "k_e8q_sc_f16",
        "k_e8q_sc_u8",
        "k_ood_flag",
        "k_tail_fb_i8",
        "k_tail_sc_f16",
        "v_2b_u16",
        "v_2b_sc_f16",
        "v_2b_sc_u8",
    ]
    bufs = {k: _FakeTensor(0x2000 + i * 16) for i, k in enumerate(buf_keys)}
    spec = KVv2ScheduleSpec(128, 16, 4, 6, 8, 0, scale_mode=1, codec_mode=0, v_apply_fwht=True)
    pt = _FakeTensor(0x3000, shape=(2, 64))

    app = QuantAppendLauncherV2(
        fake_bridge,
        p_ez_k=_FakeTensor(0x4000),
        tau_ood_sq=None,
        e8_cb_f32=_FakeTensor(0x4100),
        page_table=pt,
        bufs=bufs,
        spec=spec,
        n_kv_heads=4,
        mu_k_pre=_FakeTensor(0x4200),
        rope_cos=_FakeTensor(0x4300),
        rope_sin=_FakeTensor(0x4400),
    )
    assert len(app._args) == 39
    arr_id_before = id(app._arr)
    app.launch(0xAAA1, 0xBBB1, s_new=1, start_pos=17, b_sz=2, stream_ptr=0)
    app.launch(0xAAA2, 0xBBB2, s_new=4, start_pos=18, b_sz=2, stream_ptr=0)
    assert id(app._arr) == arr_id_before
    assert app._k_ptr.value == 0xAAA2
    assert app._v_ptr.value == 0xBBB2
    assert app._s_new.value == 4
    assert app._start_pos.value == 18

    dec = GqaDecodeLauncherV2(
        fake_bridge,
        page_table=pt,
        bufs=bufs,
        e8_cb_f32=_FakeTensor(0x4100),
        partial_max=_FakeTensor(0x5000),
        partial_sum=_FakeTensor(0x5100),
        partial_out=_FakeTensor(0x5200),
        out_f32=_FakeTensor(0x5300),
        spec=spec,
        n_q_heads=28,
        n_kv_heads=4,
        inv_sqrt_d=0.088388,
        mu_k_pre=_FakeTensor(0x4200),
    )
    assert len(dec._args1) == 43  # 41 v2.1 args + T7 seed_max & skip_tau
    assert len(dec._args2) == 8
    arr1_id = id(dec._arr1)
    dec.launch(0xCCC1, 0xDDD1, seq_len=512, n_splits=8, b_sz=2, stream_ptr=0)
    dec.launch(0xCCC2, 0xDDD2, seq_len=513, n_splits=12, b_sz=2, stream_ptr=0)
    assert id(dec._arr1) == arr1_id
    assert dec._q_ez_ptr.value == 0xCCC2
    assert dec._q_raw_ptr.value == 0xDDD2
    assert dec._seq_len.value == 513
    assert dec._n_splits1.value == 12
    assert dec._n_splits2.value == 12
    # 2 appends + 2 * (decode + reduce) = 6 launches
    assert len(calls) == 6
    assert calls[-2][0] == 0x1003
    assert calls[-1][0] == 0x1002
