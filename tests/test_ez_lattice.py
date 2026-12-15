"""Unit & parity tests for EZ-Lattice (Python planner, lattices, C++20 nanobind, zero-header CUDA)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ez_lattice.lattices import (
    build_default_catalog,
    quantize_band_exact,
    verify_algebraic_invariants,
)
from ez_lattice.planner import (
    build_fused_transform,
    fit_spectral_basis,
    get_palette_for_dim,
    ledoit_wolf_cov,
    orthogonal_band_equalizer,
    plan_ez_lattice_schedule,
    quantize_with_schedule,
    reconstruct_to_ambient,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_algebraic_invariants_exact() -> None:
    inv = verify_algebraic_invariants()
    assert all(inv.values()), f"Algebraic invariants failed: {inv}"


def test_orthogonal_band_equalizers() -> None:
    for w in (1, 4, 8, 12, 16, 24, 48, 96, 128):
        h = orthogonal_band_equalizer(w)
        assert h.shape == (w, w)
        assert np.allclose(h.T @ h, np.eye(w), atol=1e-11)


def test_ledoit_wolf_isotropic_collapse() -> None:
    rng = np.random.default_rng(42)
    x_iso = rng.standard_normal((2000, 128))
    _, alpha_iso = ledoit_wolf_cov(x_iso)
    assert alpha_iso > 0.90, f"Expected near-1.0 LW shrinkage on isotropic N(0,I), got {alpha_iso}"

    # Strongly anisotropic data should have near-0 shrinkage
    scales = np.geomspace(10.0, 0.05, 128)
    x_aniso = rng.standard_normal((2000, 128)) * scales[None, :]
    _, alpha_aniso = ledoit_wolf_cov(x_aniso)
    assert alpha_aniso < 0.05, f"Expected tiny LW shrinkage on anisotropic data, got {alpha_aniso}"


def test_metadata_exact_dp_budget_and_pythagorean_tail() -> None:
    rng = np.random.default_rng(7)
    d = 128
    scales = np.geomspace(8.0, 0.02, d)
    x = rng.standard_normal((512, d)) * scales[None, :]
    basis = fit_spectral_basis(x)
    cat = build_default_catalog()
    pal, topc = get_palette_for_dim(d, cat)

    target_bits = 144  # Exact 1.125 bpd incl. all metadata
    sched = plan_ez_lattice_schedule(
        np.asarray(basis["weights"], dtype=np.float64),
        target_total_bits=target_bits,
        palette=pal,
        top_codecs=topc,
        allow_drop=True,
    )
    assert sched.total_bits_per_vec <= target_bits
    assert sched.metadata_bits_per_vec >= 16

    u = np.asarray(basis["U_x"], dtype=np.float64)
    p_ez, _, u_tail = build_fused_transform(u, u, sched)
    z_hat, tail_norms_explicit, _ = quantize_with_schedule(x, p_ez, sched, u_tail_x=u_tail)
    _, tail_norms_pythag, _ = quantize_with_schedule(x, p_ez, sched, u_tail_x=None)
    # Zero-matvec Pythagorean tail norm MUST match explicit U_tail projection!
    assert np.allclose(tail_norms_explicit, tail_norms_pythag, atol=1e-6)

    x_rec = reconstruct_to_ambient(
        z_hat, p_ez, u, np.asarray(basis["U_x_inv"], dtype=np.float64), sched
    )
    mse = float(np.mean(np.sum((x - x_rec) ** 2, axis=1)))
    sig = float(np.mean(np.sum(x**2, axis=1)))
    assert 10.0 * np.log10(sig / mse) > 10.0


def test_biorthogonal_query_inner_product_invariance() -> None:
    rng = np.random.default_rng(99)
    d = 64
    x = rng.standard_normal((256, d)) * np.geomspace(4.0, 0.2, d)[None, :]
    q = rng.standard_normal((128, d)) * np.geomspace(0.2, 4.0, d)[None, :]
    basis = fit_spectral_basis(x, q_train=q, query_mode="biorthogonal")
    u_x = np.asarray(basis["U_x"], dtype=np.float64)
    u_q = np.asarray(basis["U_q"], dtype=np.float64)
    # Exact <U_q q, U_x x> == <q, x>!
    ip_orig = q @ x.T
    ip_rot = (q @ u_q.T) @ (x @ u_x.T).T
    assert np.allclose(ip_orig, ip_rot, atol=1e-9)


def test_quantize_all_codecs_finite() -> None:
    rng = np.random.default_rng(11)
    x24 = rng.standard_normal((32, 48))
    for name in ("DROP_0b", "GolayG8_033b", "GolayG24_050b", "LeechShape3_075b", "TwoGolay_100b"):
        xh = quantize_band_exact(x24, name)
        assert xh.shape == x24.shape
        assert np.all(np.isfinite(xh))
    x16 = rng.standard_normal((32, 32))
    for name in (
        "NR16_050b",
        "E8Q_100b",
        "NV_E8_200b",
        "NV_BW16_200b",
        "TopScalar_4b",
        "TopScalar_8b",
    ):
        xh = quantize_band_exact(x16, name)
        assert xh.shape == x16.shape
        assert np.all(np.isfinite(xh))


def test_cuda_source_zero_includes() -> None:
    cu_path = REPO_ROOT / "cuda" / "ez_lattice_sm89.cu"
    assert cu_path.exists()
    text = cu_path.read_text(encoding="utf-8")
    for line in text.splitlines():
        assert not line.lstrip().startswith("#include"), f"Wall #4 violated: {line}"


def test_cpp_nanobind_parity_and_capcover() -> None:
    ext = pytest.importorskip("ez_lattice._ez_lattice_ext")
    rng = np.random.default_rng(2026)
    n, d = 1024, 96
    z = (rng.standard_normal((n, d)) * np.geomspace(3.0, 0.1, d)[None, :]).astype(np.float32)
    q = (rng.standard_normal(d) * np.geomspace(2.0, 0.2, d)).astype(np.float32)
    bands = [
        ext.BandDescriptor(0, 8, ext.BandCodec.TopScalar4b, True),
        ext.BandDescriptor(8, 16, ext.BandCodec.E8Q, True),
        ext.BandDescriptor(24, 24, ext.BandCodec.TwoGolay, False),
        ext.BandDescriptor(48, 24, ext.BandCodec.GolayG24, False),
        ext.BandDescriptor(72, 24, ext.BandCodec.Drop0b, False),
    ]
    idx = ext.SplitSlabIndex()
    idx.build(z, bands)
    s_sc, e_sc = idx.score_all(q, True)
    s_si, e_si = idx.score_all(q, False)
    assert np.array_equal(
        np.asarray(s_sc, dtype=np.float32).view(np.uint32),
        np.asarray(s_si, dtype=np.float32).view(np.uint32),
    )
    assert np.array_equal(
        np.asarray(e_sc, dtype=np.float32).view(np.uint32),
        np.asarray(e_si, dtype=np.float32).view(np.uint32),
    )

    # CapCover zero-FN assertion
    exact_ips = z @ q
    tau = float(np.percentile(exact_ips, 95.0))
    passes, _ = idx.capcover_filter(q, tau, 1e-4, False)
    p_arr = np.asarray(passes, dtype=np.uint8) != 0
    assert int(np.sum((exact_ips >= tau) & (~p_arr))) == 0


def test_z3_sympy_analytic_certificates() -> None:
    from proofs.symbolic.verify_ez_analytic import test_symbolic_certificates

    test_symbolic_certificates()
