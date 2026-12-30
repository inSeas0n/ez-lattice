"""CPU-only (0 B GPU) & GPU-gated parity tests for `.ezkv` -> NVRTC v2.1 bridge helpers."""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ez_lattice.ezkv_codec import (
    EZKV_HEADER_STRUCT,
    EZKV_MAGIC,
    EZKV_SHA256_SIZE,
    EZKV_VERSION,
    PROFILE_EZLATTICE2_64B,
    PROFILE_EZLATTICE3_96B,
    EzKvArtifact,
    EzKvHeader,
    build_identity_ezkv_artifact,
    write_ezkv_artifact,
)
from ez_lattice.kv_v2 import PAGE_SIZE_V2, KvV2Calibration
from ez_lattice.nvrtc_kv_v2 import (
    GqaDecodeLauncherV2,
    KVv2ScheduleSpec,
    NvrtcKVv2Bridge,
    QuantAppendLauncherV2,
    alloc_paged_kv_buffers_v2,
    build_p_ez_k_from_dim_perm,
    ezkv_to_kv_v2_schedule_spec,
    pack_ezkv_device_buffers,
)

_DEFAULT_SPHERELUT_V2_3_DIR = Path(__file__).resolve().parents[2] / "SphereLUT" / "results" / "v2_3"
SPHERELUT_V2_3_DIR = Path(
    os.environ.get("EZLATTICE_SPHERELUT_V2_3_DIR", str(_DEFAULT_SPHERELUT_V2_3_DIR))
)


def _cuda_sm89_available() -> bool:
    """Short-circuit at 0 B GPU when CUDA_VISIBLE_DEVICES disables CUDA."""
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip() in ("", "-1", "none", "None"):
        return False
    try:
        import torch
    except Exception:
        return False
    return bool(torch.cuda.is_available())


def _make_sample_artifact(
    *,
    profile_id: int = PROFILE_EZLATTICE2_64B,
    num_layers: int = 3,
    num_kv_heads: int = 4,
    head_dim: int = 128,
    seed: int = 20261227,
) -> EzKvArtifact:
    rng = np.random.default_rng(seed)
    half = head_dim // 2
    perm = np.empty((num_layers, num_kv_heads, half), dtype=np.uint8)
    for li in range(num_layers):
        for hi in range(num_kv_heads):
            perm[li, hi] = rng.permutation(half).astype(np.uint8)
    header = EzKvHeader(
        magic=EZKV_MAGIC,
        version=EZKV_VERSION,
        profile_id=profile_id,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        sink_tokens=4,
        recency_tokens=64,
        flags=1,
        model_sha256_prefix=bytes(range(16)),
    )
    mu_k = rng.standard_normal((num_layers, num_kv_heads, head_dim)).astype(np.float32)
    top_cnt = np.full((num_layers, num_kv_heads), min(8, half), dtype=np.uint8)
    ood_cap = rng.uniform(10.0, 250.0, size=(num_layers, num_kv_heads)).astype(np.float32)
    return EzKvArtifact(
        header=header,
        mu_k_pre=mu_k,
        perm_pairs=perm,
        top_pair_count=top_cnt,
        ood_cap_scale=ood_cap,
    )


def _reseal_blob(body: bytes) -> bytes:
    return body + hashlib.sha256(body).digest()


class _FakeTensor:
    def __init__(self, ptr: int, shape: tuple[int, ...], dtype: Any = None) -> None:
        self._ptr = ptr
        self.shape = shape
        self.dtype = dtype

    def data_ptr(self) -> int:
        return self._ptr


# ---------------------------------------------------------------------------
# 1. Positive CPU Tests (0 B GPU): Synthetic Profile 1 & Profile 2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("profile_id", "head_dim", "expected_total", "expected_k", "expected_v", "expected_entry"),
    [
        (PROFILE_EZLATTICE2_64B, 128, 64, 31.0, 33.0, 581),
        (PROFILE_EZLATTICE3_96B, 128, 96, 46.0, 50.0, 581),
        (PROFILE_EZLATTICE2_64B, 64, 34, 17.0, 17.0, 293),
        (PROFILE_EZLATTICE3_96B, 64, 50, 24.0, 26.0, 293),
    ],
)
def test_ezkv_schedule_spec_and_pack_profiles_synthetic(
    tmp_path: Path,
    profile_id: int,
    head_dim: int,
    expected_total: int,
    expected_k: float,
    expected_v: float,
    expected_entry: int,
) -> None:
    art = _make_sample_artifact(
        profile_id=profile_id, num_layers=3, num_kv_heads=4, head_dim=head_dim
    )
    ezkv_path = tmp_path / f"synth_p{profile_id}_d{head_dim}.ezkv"
    write_ezkv_artifact(ezkv_path, art)
    raw = ezkv_path.read_bytes()
    calib = KvV2Calibration.from_ezkv(ezkv_path)

    for src in (art, ezkv_path, raw, calib):
        spec = ezkv_to_kv_v2_schedule_spec(
            src,
            max_seq_len=2048,
            page_size=PAGE_SIZE_V2,
            expected_model_sha256=bytes(range(16)),
        )
        assert isinstance(spec, KVv2ScheduleSpec)
        assert spec.head_dim == head_dim
        assert spec.num_kv_heads == 4
        assert spec.profile_id == profile_id
        assert spec.max_seq_len == 2048
        assert spec.page_size == PAGE_SIZE_V2
        assert spec.max_pages == 128
        assert spec.sink_tokens == 4
        assert spec.recency_tokens == 64

        budget = spec.exact_bytes(ood_rate=0.0)
        assert abs(budget["k_bytes"] - expected_k) < 1e-9
        assert abs(budget["v_bytes"] - expected_v) < 1e-9
        assert abs(budget["total_bytes_per_tok_head"] - float(expected_total)) < 1e-9

    if head_dim == 128:
        calib_acc = calib.exact_bytes_per_tok_head()
        assert calib_acc["total_bytes"] == expected_total
        assert abs(calib_acc["kv_v2_total_bytes"] - float(expected_total)) < 1e-9

    expected_sha = raw[-EZKV_SHA256_SIZE:]
    for li in range(art.num_layers):
        packed = pack_ezkv_device_buffers(
            ezkv_path, layer_idx=li, expected_model_sha256=bytes(range(16)).hex()
        )
        assert set(packed.keys()) == {
            "mu_k_pre",
            "dim_perm",
            "top_pair_count",
            "ood_cap_scale",
            "per_head_byte_stride",
            "ezkv_entry_byte_stride",
            "sha256_digest",
        }
        for arr in packed.values():
            assert isinstance(arr, np.ndarray)
            assert arr.flags.c_contiguous

        assert packed["mu_k_pre"].shape == (4, head_dim)
        assert packed["mu_k_pre"].dtype == np.float32
        assert np.array_equal(packed["mu_k_pre"], art.mu_k_pre[li])

        assert packed["dim_perm"].shape == (4, head_dim)
        assert packed["dim_perm"].dtype == np.int32
        half = head_dim // 2
        for hi in range(4):
            row = packed["dim_perm"][hi]
            assert np.array_equal(np.sort(row), np.arange(head_dim, dtype=np.int32))
            assert np.array_equal(row[1::2] - row[0::2], np.full(half, half, dtype=np.int32))

        assert packed["top_pair_count"].shape == (4,)
        assert packed["top_pair_count"].dtype == np.int32
        assert np.array_equal(packed["top_pair_count"], art.top_pair_count[li].astype(np.int32))

        assert packed["ood_cap_scale"].shape == (4,)
        assert packed["ood_cap_scale"].dtype == np.float32
        assert np.array_equal(packed["ood_cap_scale"], art.ood_cap_scale[li])

        assert packed["per_head_byte_stride"].shape == (1,)
        assert packed["per_head_byte_stride"].dtype == np.int64
        assert int(packed["per_head_byte_stride"][0]) == expected_total

        assert packed["ezkv_entry_byte_stride"].shape == (1,)
        assert packed["ezkv_entry_byte_stride"].dtype == np.int64
        assert int(packed["ezkv_entry_byte_stride"][0]) == expected_entry

        assert packed["sha256_digest"].shape == (EZKV_SHA256_SIZE,)
        assert packed["sha256_digest"].dtype == np.uint8
        assert packed["sha256_digest"].tobytes() == expected_sha

        p_ez_k = build_p_ez_k_from_dim_perm(packed["dim_perm"], spec)
        assert p_ez_k.shape == (4, head_dim, head_dim)
        assert p_ez_k.dtype == np.float32
        assert p_ez_k.flags.c_contiguous
        eye = np.eye(head_dim, dtype=np.float32)
        for hi in range(4):
            err = float(np.max(np.abs(p_ez_k[hi].T @ p_ez_k[hi] - eye)))
            assert err < 1e-5


def test_launcher_from_ezkv_cpu_mock_zero_gpu(tmp_path: Path) -> None:
    """Verify QuantAppendLauncherV2.from_ezkv & GqaDecodeLauncherV2.from_ezkv at 0 B GPU."""
    art = _make_sample_artifact(
        profile_id=PROFILE_EZLATTICE2_64B, num_layers=2, num_kv_heads=4, head_dim=128
    )
    ezkv_path = tmp_path / "launcher_test.ezkv"
    write_ezkv_artifact(ezkv_path, art)

    calls: list[int] = []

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
        calls.append(int(fn.value or 0))
        return 0

    fake_bridge: Any = SimpleNamespace(
        cuda=SimpleNamespace(cuLaunchKernel=_fake_launch),
        fn_quant_append=ctypes.c_void_p(0x2101),
        fn_reduce_v2=ctypes.c_void_p(0x2102),
        fn_decode_map={(0, 7, 128): ctypes.c_void_p(0x2103)},
        _nv_e8_lut_u32=_FakeTensor(0x9000, (65536,)),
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
    bufs = {k: _FakeTensor(0x3000 + i * 32, (16,)) for i, k in enumerate(buf_keys)}
    pt = _FakeTensor(0x4000, shape=(2, 32))
    e8_cb = _FakeTensor(0x4100, shape=(256, 8))

    uploaded: list[tuple[tuple[int, ...], str]] = []
    next_ptr = [0x8000]

    def _mock_upload(arr: np.ndarray) -> _FakeTensor:
        assert arr.flags.c_contiguous
        uploaded.append((arr.shape, str(arr.dtype)))
        ptr = next_ptr[0]
        next_ptr[0] += 0x1000
        return _FakeTensor(ptr, arr.shape, arr.dtype)

    app = QuantAppendLauncherV2.from_ezkv(
        fake_bridge,
        ezkv_path,
        layer_idx=1,
        e8_cb_f32=e8_cb,
        page_table=pt,
        bufs=bufs,
        max_seq_len=512,
        upload_fn=_mock_upload,
    )
    assert app.schedule_spec.head_dim == 128
    assert app.schedule_spec.num_kv_heads == 4
    assert app.schedule_spec.max_pages == 32
    assert app.ezkv_buffers is not None
    assert len(app._owned_refs) == 2  # mu_k_pre + p_ez_k kept strongly referenced
    assert uploaded == [((4, 128), "float32"), ((4, 128, 128), "float32")]
    assert len(app._args) == 39

    app.launch(0xAAA1, 0xBBB1, s_new=2, start_pos=0, b_sz=2)
    assert calls == [0x2101]

    uploaded.clear()
    dec = GqaDecodeLauncherV2.from_ezkv(
        fake_bridge,
        ezkv_path,
        layer_idx=1,
        page_table=pt,
        bufs=bufs,
        e8_cb_f32=e8_cb,
        partial_max=_FakeTensor(0x5000, (2, 28, 4)),
        partial_sum=_FakeTensor(0x5100, (2, 28, 4)),
        partial_out=_FakeTensor(0x5200, (2, 28, 4, 128)),
        out_f32=_FakeTensor(0x5300, (2, 28, 128)),
        n_q_heads=28,
        max_seq_len=512,
        upload_fn=_mock_upload,
    )
    assert dec.schedule_spec.head_dim == 128
    assert dec.schedule_spec.num_kv_heads == 4
    assert dec.ezkv_buffers is not None
    assert len(dec._owned_refs) == 1  # mu_k_pre kept strongly referenced
    assert uploaded == [((4, 128), "float32")]
    assert len(dec._args1) == 43  # 41 v2.1 args + T7 seed_max & skip_tau
    assert len(dec._args2) == 8

    dec.launch(0xCCC1, 0xDDD1, seq_len=64, n_splits=4, b_sz=2)
    assert calls == [0x2101, 0x2103, 0x2102]


# ---------------------------------------------------------------------------
# 2. Read-Only Sibling SphereLUT `.ezkv` Validation (Gracefully Skipped if Absent)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "exp_layers", "exp_kv_heads", "exp_head_dim", "exp_profile", "exp_bytes"),
    [
        ("qwen3_0p6b.ezkv", 28, 8, 128, PROFILE_EZLATTICE2_64B, 64),
        ("qwen25_7b.ezkv", 28, 4, 128, PROFILE_EZLATTICE2_64B, 64),
        ("qwen3_14b.ezkv", 40, 8, 128, PROFILE_EZLATTICE2_64B, 64),
    ],
)
def test_readonly_sibling_spherelut_ezkv_bridge(
    filename: str,
    exp_layers: int,
    exp_kv_heads: int,
    exp_head_dim: int,
    exp_profile: int,
    exp_bytes: int,
) -> None:
    path = SPHERELUT_V2_3_DIR / filename
    if not path.is_file():
        pytest.skip(f"Optional sibling SphereLUT artifact not present: {filename}")

    raw = path.read_bytes()
    spec = ezkv_to_kv_v2_schedule_spec(path, max_seq_len=4096, page_size=PAGE_SIZE_V2)
    assert spec.head_dim == exp_head_dim
    assert spec.num_kv_heads == exp_kv_heads
    assert spec.profile_id == exp_profile
    assert spec.max_pages == 256

    budget = spec.exact_bytes(ood_rate=0.0)
    assert abs(budget["total_bytes_per_tok_head"] - float(exp_bytes)) < 1e-9
    assert abs(budget["compression_vs_fp16"] - 8.0) < 1e-9

    half = exp_head_dim // 2
    ref_dims = np.arange(exp_head_dim, dtype=np.int32)
    ref_step = np.full(half, half, dtype=np.int32)
    expected_sha = raw[-EZKV_SHA256_SIZE:]

    for li in range(exp_layers):
        packed = pack_ezkv_device_buffers(path, layer_idx=li)
        assert packed["mu_k_pre"].shape == (exp_kv_heads, exp_head_dim)
        assert packed["mu_k_pre"].dtype == np.float32
        assert np.all(np.isfinite(packed["mu_k_pre"]))
        assert packed["dim_perm"].shape == (exp_kv_heads, exp_head_dim)
        assert packed["dim_perm"].dtype == np.int32
        assert packed["top_pair_count"].shape == (exp_kv_heads,)
        assert packed["top_pair_count"].dtype == np.int32
        assert packed["ood_cap_scale"].shape == (exp_kv_heads,)
        assert packed["ood_cap_scale"].dtype == np.float32
        assert np.all(np.isfinite(packed["ood_cap_scale"]))
        assert np.all(packed["ood_cap_scale"] >= 0.0)
        assert int(packed["per_head_byte_stride"][0]) == exp_bytes
        assert packed["sha256_digest"].tobytes() == expected_sha

        for hi in range(exp_kv_heads):
            row = packed["dim_perm"][hi]
            assert np.array_equal(np.sort(row), ref_dims)
            assert np.array_equal(row[1::2] - row[0::2], ref_step)

    # Confirm exact boundary layer_idx == exp_layers fails closed
    with pytest.raises(ValueError, match="layer_idx"):
        pack_ezkv_device_buffers(path, layer_idx=exp_layers)


# ---------------------------------------------------------------------------
# 3. Hard-Negative Fail-Closed CPU Tests (All MUST Raise `ValueError`)
# ---------------------------------------------------------------------------


def test_hard_negative_layer_idx_bounds_and_coercion() -> None:
    art = _make_sample_artifact(num_layers=3, num_kv_heads=2, head_dim=128)
    bad_indices: list[Any] = [-1, -100, 3, 99, True, False, np.bool_(True), 0.0, 1.5, "0", None]
    for bad in bad_indices:
        with pytest.raises(ValueError, match="layer_idx"):
            pack_ezkv_device_buffers(art, layer_idx=bad)


def test_hard_negative_schedule_spec_params_and_coercion() -> None:
    art = _make_sample_artifact(num_layers=2, num_kv_heads=4, head_dim=128)

    bad_seqs: list[Any] = [0, -16, True, False, 128.0, "128", 1 << 32]
    for bad_seq in bad_seqs:
        with pytest.raises(ValueError, match="max_seq_len"):
            ezkv_to_kv_v2_schedule_spec(art, max_seq_len=bad_seq)

    bad_pages: list[Any] = [0, -16, 8, 15, 32, True, False, 16.0, "16"]
    for bad_ps in bad_pages:
        with pytest.raises(ValueError, match="page_size"):
            ezkv_to_kv_v2_schedule_spec(art, page_size=bad_ps)

    bad_scales: list[Any] = [-1, 2, True, False, 1.0]
    for bad_sm in bad_scales:
        with pytest.raises(ValueError, match="scale_mode"):
            ezkv_to_kv_v2_schedule_spec(art, scale_mode=bad_sm)

    bad_codecs: list[Any] = [-1, 2, True, False, 0.0]
    for bad_cm in bad_codecs:
        with pytest.raises(ValueError, match="codec_mode"):
            ezkv_to_kv_v2_schedule_spec(art, codec_mode=bad_cm)

    bad_fwhts: list[Any] = [1, 0, "true", None]
    for bad_fwht in bad_fwhts:
        with pytest.raises(ValueError, match="v_apply_fwht"):
            ezkv_to_kv_v2_schedule_spec(art, v_apply_fwht=bad_fwht)

    bad_betas: list[Any] = [
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
        1e-40,
        1e-320,
        1e40,
        10**400,
        True,
        False,
        "1.0",
    ]
    for bad_beta in bad_betas:
        with pytest.raises(ValueError, match="beta"):
            ezkv_to_kv_v2_schedule_spec(art, beta=bad_beta)


def test_hard_negative_unsupported_and_corrupt_ezkv() -> None:
    # Unsupported even head_dims (valid in generic container, unsupported by sm_89 kernels)
    for bad_hd in (16, 32, 96, 256, 512):
        art_bad_hd = build_identity_ezkv_artifact(num_layers=1, num_kv_heads=2, head_dim=bad_hd)
        with pytest.raises(ValueError, match="head_dim"):
            ezkv_to_kv_v2_schedule_spec(art_bad_hd)
        with pytest.raises(ValueError, match="head_dim"):
            pack_ezkv_device_buffers(art_bad_hd, layer_idx=0)

    # Odd head_dim container with resealed SHA-256 MUST fail closed
    raw_odd = EZKV_HEADER_STRUCT.pack(
        EZKV_MAGIC,
        EZKV_VERSION,
        PROFILE_EZLATTICE2_64B,
        1,
        1,
        127,
        4,
        64,
        0,
        b"\x00" * 16,
        b"\x00" * 8,
    )
    odd_blob = _reseal_blob(raw_odd + b"\x00" * 600)
    with pytest.raises(ValueError, match="head_dim"):
        ezkv_to_kv_v2_schedule_spec(odd_blob)
    with pytest.raises(ValueError, match="head_dim"):
        pack_ezkv_device_buffers(odd_blob, layer_idx=0)

    # Corrupt/truncated bytes and tampered SHA-256
    clean = _make_sample_artifact(num_layers=1, num_kv_heads=2, head_dim=128)
    raw = bytearray(clean.to_bytes())
    with pytest.raises(ValueError, match="Truncated"):
        ezkv_to_kv_v2_schedule_spec(bytes(raw[:32]))
    tampered = bytearray(raw)
    tampered[-1] ^= 0xFF
    with pytest.raises(ValueError, match="SHA-256"):
        ezkv_to_kv_v2_schedule_spec(bytes(tampered))
    with pytest.raises(ValueError, match="SHA-256"):
        pack_ezkv_device_buffers(bytes(tampered), layer_idx=0)

    # Non-finite mu_k_pre & ood_cap_scale
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_mu = _make_sample_artifact(num_layers=1, num_kv_heads=2, head_dim=128)
        bad_mu.mu_k_pre[0, 0, 0] = np.float32(bad_val)
        with pytest.raises(ValueError, match="Non-finite"):
            ezkv_to_kv_v2_schedule_spec(bad_mu)
        with pytest.raises(ValueError, match="Non-finite"):
            pack_ezkv_device_buffers(bad_mu, layer_idx=0)

        bad_cap = _make_sample_artifact(num_layers=1, num_kv_heads=2, head_dim=128)
        bad_cap.ood_cap_scale[0, 1] = np.float32(bad_val)
        with pytest.raises(ValueError, match="Non-finite"):
            pack_ezkv_device_buffers(bad_cap, layer_idx=0)

    # Out-of-range uint8 wraparound in top_pair_count
    bad_u8 = _make_sample_artifact(num_layers=1, num_kv_heads=2, head_dim=128)
    bad_u8.top_pair_count = np.array([[256, 8]], dtype=np.int64)
    with pytest.raises(ValueError, match="top_pair_count"):
        ezkv_to_kv_v2_schedule_spec(bad_u8)
    with pytest.raises(ValueError, match="top_pair_count"):
        pack_ezkv_device_buffers(bad_u8, layer_idx=0)

    # Invalid source type
    bad_sources: list[Any] = [None, 123, 3.14, ["not_a_path"]]
    for bad_src in bad_sources:
        with pytest.raises(ValueError, match="Unsupported"):
            ezkv_to_kv_v2_schedule_spec(bad_src)


def test_hard_negative_launcher_from_ezkv_validation() -> None:
    art = _make_sample_artifact(num_layers=2, num_kv_heads=4, head_dim=128)
    fake_bridge: Any = SimpleNamespace(
        cuda=SimpleNamespace(cuLaunchKernel=lambda *a: 0),
        fn_quant_append=ctypes.c_void_p(0x1),
        fn_reduce_v2=ctypes.c_void_p(0x2),
        fn_decode_map={(0, 7, 128): ctypes.c_void_p(0x3)},
        _nv_e8_lut_u32=_FakeTensor(0x9000, (65536,)),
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
    bufs = {k: _FakeTensor(0x3000 + i * 16, (8,)) for i, k in enumerate(buf_keys)}
    pt_small = _FakeTensor(0x4000, shape=(1, 4))  # 64 tokens capacity
    e8_cb = _FakeTensor(0x4100, shape=(256, 8))

    # Insufficient page_table capacity for max_seq_len
    with pytest.raises(ValueError, match="page_table"):
        QuantAppendLauncherV2.from_ezkv(
            fake_bridge,
            art,
            layer_idx=0,
            e8_cb_f32=e8_cb,
            page_table=pt_small,
            bufs=bufs,
            max_seq_len=512,
            upload_fn=lambda a: _FakeTensor(0x7000, a.shape),
        )

    # Missing upload_fn/device when fake tensors lack .device
    with pytest.raises(ValueError, match="upload_fn"):
        QuantAppendLauncherV2.from_ezkv(
            fake_bridge,
            art,
            layer_idx=0,
            e8_cb_f32=e8_cb,
            page_table=pt_small,
            bufs=bufs,
        )

    # Non-multiple n_q_heads & bool coercion trap on GqaDecodeLauncherV2.from_ezkv
    bad_nqs: list[Any] = [0, -4, 7, 15, True, False, 28.0]
    for bad_nq in bad_nqs:
        with pytest.raises(ValueError, match="n_q_heads"):
            GqaDecodeLauncherV2.from_ezkv(
                fake_bridge,
                art,
                layer_idx=0,
                page_table=pt_small,
                bufs=bufs,
                e8_cb_f32=e8_cb,
                partial_max=_FakeTensor(0x5000, (1, 28, 2)),
                partial_sum=_FakeTensor(0x5100, (1, 28, 2)),
                partial_out=_FakeTensor(0x5200, (1, 28, 2, 128)),
                out_f32=_FakeTensor(0x5300, (1, 28, 128)),
                n_q_heads=bad_nq,
                upload_fn=lambda a: _FakeTensor(0x7000, a.shape),
            )

    bad_invs: list[Any] = [0.0, -0.1, float("nan"), float("inf"), 1e40, 1e-46, 10**400, True]
    for bad_inv in bad_invs:
        with pytest.raises(ValueError, match="inv_sqrt_d"):
            GqaDecodeLauncherV2.from_ezkv(
                fake_bridge,
                art,
                layer_idx=0,
                page_table=pt_small,
                bufs=bufs,
                e8_cb_f32=e8_cb,
                partial_max=_FakeTensor(0x5000, (1, 28, 2)),
                partial_sum=_FakeTensor(0x5100, (1, 28, 2)),
                partial_out=_FakeTensor(0x5200, (1, 28, 2, 128)),
                out_f32=_FakeTensor(0x5300, (1, 28, 128)),
                n_q_heads=28,
                inv_sqrt_d=bad_inv,
                upload_fn=lambda a: _FakeTensor(0x7000, a.shape),
            )

    # 3D+ and zero-batch page_table shapes MUST fail closed in both factories
    for bad_shape in ((1, 16, 1), (0, 16), (1, 0), (16,), ()):
        pt_bad = _FakeTensor(0x4000, shape=bad_shape)
        with pytest.raises(ValueError, match="page_table"):
            QuantAppendLauncherV2.from_ezkv(
                fake_bridge,
                art,
                layer_idx=0,
                e8_cb_f32=e8_cb,
                page_table=pt_bad,
                bufs=bufs,
                upload_fn=lambda a: _FakeTensor(0x7000, a.shape),
            )
        with pytest.raises(ValueError, match="page_table"):
            GqaDecodeLauncherV2.from_ezkv(
                fake_bridge,
                art,
                layer_idx=0,
                page_table=pt_bad,
                bufs=bufs,
                e8_cb_f32=e8_cb,
                partial_max=_FakeTensor(0x5000, (1, 28, 2)),
                partial_sum=_FakeTensor(0x5100, (1, 28, 2)),
                partial_out=_FakeTensor(0x5200, (1, 28, 2, 128)),
                out_f32=_FakeTensor(0x5300, (1, 28, 128)),
                n_q_heads=28,
                upload_fn=lambda a: _FakeTensor(0x7000, a.shape),
            )


def test_hard_negative_rope_pair_splitting_and_profile2_sm89_gate() -> None:
    """Reject RoPE-pair-splitting dim_perm and gate Profile 2 (v_resid_e8q) on sm_89."""
    from bench.bench_ezkv_sm89 import run_live_sm89_benchmark, validate_target_dry_run

    # 1. RoPE-pair-splitting permutations in build_p_ez_k_from_dim_perm MUST raise ValueError
    art_p1 = _make_sample_artifact(
        profile_id=PROFILE_EZLATTICE2_64B, num_layers=1, num_kv_heads=1, head_dim=128
    )
    spec_p1 = ezkv_to_kv_v2_schedule_spec(art_p1)

    split_identity = np.arange(128, dtype=np.int32).reshape(1, 128)
    with pytest.raises(ValueError, match="RoPE"):
        build_p_ez_k_from_dim_perm(split_identity, spec_p1)

    # Even slots stay in [0..63], but odd slots swap two partners -> breaks (j, j + 64) pairing
    valid_perm = pack_ezkv_device_buffers(art_p1, layer_idx=0)["dim_perm"].copy()
    valid_perm[0, 1], valid_perm[0, 3] = valid_perm[0, 3], valid_perm[0, 1]
    with pytest.raises(ValueError, match="RoPE"):
        build_p_ez_k_from_dim_perm(valid_perm, spec_p1)

    # 2. Profile 2 (96 B, v_resid_e8q_blk > 0) works for host spec/packing, but fails closed on sm_89
    fake_bridge: Any = SimpleNamespace(
        cuda=SimpleNamespace(cuLaunchKernel=lambda *a: 0),
        fn_quant_append=ctypes.c_void_p(0x1),
        fn_reduce_v2=ctypes.c_void_p(0x2),
        fn_decode_map={(0, 7, 128): ctypes.c_void_p(0x3), (0, 4, 64): ctypes.c_void_p(0x4)},
        _nv_e8_lut_u32=_FakeTensor(0x9000, (65536,)),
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
    bufs = {k: _FakeTensor(0x3000 + i * 16, (8,)) for i, k in enumerate(buf_keys)}
    pt = _FakeTensor(0x4000, shape=(1, 16))
    e8_cb = _FakeTensor(0x4100, shape=(256, 8))

    for hd, n_q in ((128, 28), (64, 16)):
        art_p2 = _make_sample_artifact(
            profile_id=PROFILE_EZLATTICE3_96B, num_layers=2, num_kv_heads=4, head_dim=hd
        )
        # Host inspection & packing stay supported
        spec_p2 = ezkv_to_kv_v2_schedule_spec(art_p2)
        assert spec_p2.v_resid_e8q_blk == hd // 8
        packed_p2 = pack_ezkv_device_buffers(art_p2, layer_idx=0)
        assert packed_p2["mu_k_pre"].shape == (4, hd)

        # Device launcher factories MUST fail closed
        with pytest.raises(ValueError, match="v_resid_e8q_not_yet_in_sm89_kernel"):
            QuantAppendLauncherV2.from_ezkv(
                fake_bridge,
                art_p2,
                layer_idx=0,
                e8_cb_f32=e8_cb,
                page_table=pt,
                bufs=bufs,
                upload_fn=lambda a: _FakeTensor(0x7000, a.shape),
            )
        with pytest.raises(ValueError, match="v_resid_e8q_not_yet_in_sm89_kernel"):
            GqaDecodeLauncherV2.from_ezkv(
                fake_bridge,
                art_p2,
                layer_idx=0,
                page_table=pt,
                bufs=bufs,
                e8_cb_f32=e8_cb,
                partial_max=_FakeTensor(0x5000, (1, n_q, 2)),
                partial_sum=_FakeTensor(0x5100, (1, n_q, 2)),
                partial_out=_FakeTensor(0x5200, (1, n_q, 2, hd)),
                out_f32=_FakeTensor(0x5300, (1, n_q, hd)),
                n_q_heads=n_q,
                upload_fn=lambda a: _FakeTensor(0x7000, a.shape),
            )

        # Dry-run marks Profile 2 ready_for_sm89=False with explicit reason; live runner fails closed
        dry_row = validate_target_dry_run(
            f"p2_d{hd}", art_p2, max_seq_len=256, page_size=PAGE_SIZE_V2
        )
        assert dry_row["ready_for_sm89"] is False
        assert dry_row["sm89_unsupported_reason"] == "v_resid_e8q_not_yet_in_sm89_kernel"

        with pytest.raises(ValueError, match="v_resid_e8q_not_yet_in_sm89_kernel"):
            run_live_sm89_benchmark(
                [(f"p2_d{hd}", art_p2)],
                max_seq_len=256,
                page_size=PAGE_SIZE_V2,
                seq_len=64,
                batch_size=1,
                n_q_heads_override=None,
                warmup=1,
                iters=1,
            )

    # Confirm Profile 1 dry-run reports ready_for_sm89=True without unsupported reason
    dry_p1 = validate_target_dry_run("p1_d128", art_p1, max_seq_len=256, page_size=PAGE_SIZE_V2)
    assert dry_p1["ready_for_sm89"] is True
    assert "sm89_unsupported_reason" not in dry_p1


def test_bench_ezkv_dry_run_emits_basename_without_path_leaks(tmp_path: Path) -> None:
    """CLI dry-run emits only relative basenames with zero absolute host path strings."""
    import json

    from bench.bench_ezkv_sm89 import main as bench_main

    art = _make_sample_artifact(
        profile_id=PROFILE_EZLATTICE2_64B, num_layers=2, num_kv_heads=4, head_dim=128
    )
    ezkv_path = tmp_path / "nested" / "sample_model.ezkv"
    ezkv_path.parent.mkdir(parents=True, exist_ok=True)
    write_ezkv_artifact(ezkv_path, art)
    out_json = tmp_path / "scorecard.json"

    rc = bench_main(["--dry-run", "--ezkv", str(ezkv_path), "--out", str(out_json)])
    assert rc == 0
    raw_text = out_json.read_text(encoding="utf-8")
    assert str(tmp_path) not in raw_text
    assert str(ezkv_path.parent) not in raw_text
    payload = json.loads(raw_text)
    assert payload["ok"] is True
    assert len(payload["targets"]) == 1
    assert payload["targets"][0]["label"] == "sample_model.ezkv"
    assert payload["targets"][0]["ready_for_sm89"] is True


# ---------------------------------------------------------------------------
# 4. GPU-Gated sm_89 Parity Test (Cleanly Skipped when CUDA_VISIBLE_DEVICES='-1')
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _cuda_sm89_available(),
    reason="Requires live CUDA sm_89 GPU (cleanly skipped when CUDA_VISIBLE_DEVICES='-1' or no CUDA)",
)
def test_sm89_gpu_ezkv_launcher_parity() -> None:
    """Verify `.ezkv` -> from_ezkv launchers match slow launch API to <= 1e-5 on sm_89."""
    import torch

    from ez_lattice.lattices import get_e8_spherical_256

    dev = torch.device("cuda:0")
    _ = torch.zeros(1, device=dev)
    art = _make_sample_artifact(
        profile_id=PROFILE_EZLATTICE2_64B, num_layers=2, num_kv_heads=4, head_dim=128, seed=20261227
    )
    spec = ezkv_to_kv_v2_schedule_spec(art, max_seq_len=256, page_size=PAGE_SIZE_V2)
    packed = pack_ezkv_device_buffers(art, layer_idx=0)
    p_ez_k_np = build_p_ez_k_from_dim_perm(packed["dim_perm"], spec)

    b_sz, n_q, n_kv, hd, s_len = 1, 28, 4, 128, 128
    max_pages = 16
    bridge = NvrtcKVv2Bridge()
    try:
        max_local = max(int(a.get("local_bytes", -1)) for a in bridge.kernel_attrs.values())
        assert max_local == 0
        lut_u32 = bridge.get_nv_e8_lut_u32(torch, dev)
        e8_cb_t = torch.from_numpy(get_e8_spherical_256().astype(np.float32)).to(dev).contiguous()
        pt = torch.arange(b_sz * max_pages, dtype=torch.int32, device=dev).reshape(b_sz, max_pages)

        inv_freq = 1.0 / (10000.0 ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
        pos = np.arange(s_len + 16, dtype=np.float64)[:, None] * inv_freq[None, :]
        rcos = torch.from_numpy(np.cos(pos).astype(np.float32)).to(dev).contiguous()
        rsin = torch.from_numpy(np.sin(pos).astype(np.float32)).to(dev).contiguous()
        p_idx = np.arange(max_pages, dtype=np.float64)[:, None] * PAGE_SIZE_V2 * inv_freq[None, :]
        pcos = torch.from_numpy(np.cos(p_idx).astype(np.float32)).to(dev).contiguous()
        psin = torch.from_numpy(np.sin(p_idx).astype(np.float32)).to(dev).contiguous()
        sl_idx = np.arange(PAGE_SIZE_V2, dtype=np.float64)[:, None] * inv_freq[None, :]
        scos_t = torch.from_numpy(np.cos(sl_idx).T.astype(np.float32)).to(dev).contiguous()
        ssin_t = torch.from_numpy(np.sin(sl_idx).T.astype(np.float32)).to(dev).contiguous()

        rng = np.random.default_rng(99)
        k_in = (
            torch.from_numpy(rng.standard_normal((b_sz, n_kv, s_len, hd)).astype(np.float32))
            .to(dev, dtype=torch.bfloat16)
            .contiguous()
        )
        v_in = (
            torch.from_numpy(rng.standard_normal((b_sz, n_kv, s_len, hd)).astype(np.float32))
            .to(dev, dtype=torch.bfloat16)
            .contiguous()
        )
        q_raw = (
            torch.from_numpy(rng.standard_normal((b_sz, n_q, hd)).astype(np.float32))
            .to(dev, dtype=torch.bfloat16)
            .contiguous()
        )
        p_ez_k_t = torch.from_numpy(p_ez_k_np).to(dev).contiguous()
        mu_k_t = torch.from_numpy(packed["mu_k_pre"]).to(dev).contiguous()
        q_ez = (
            torch.einsum(
                "bhgd,hdk->bhgk",
                q_raw.view(b_sz, n_kv, n_q // n_kv, hd).float(),
                p_ez_k_t.transpose(-1, -2),
            )
            .reshape(b_sz, n_q, hd)
            .to(torch.bfloat16)
            .contiguous()
        )

        bufs_fast = alloc_paged_kv_buffers_v2(torch, b_sz * max_pages, n_kv, spec, dev)
        bufs_ref = alloc_paged_kv_buffers_v2(torch, b_sz * max_pages, n_kv, spec, dev)
        n_splits = 4
        p_max_f = torch.empty((b_sz, n_q, n_splits), dtype=torch.float32, device=dev)
        p_sum_f = torch.empty((b_sz, n_q, n_splits), dtype=torch.float32, device=dev)
        p_out_f = torch.empty((b_sz, n_q, n_splits, hd), dtype=torch.float32, device=dev)
        out_fast = torch.empty((b_sz, n_q, hd), dtype=torch.float32, device=dev)

        p_max_r = torch.empty_like(p_max_f)
        p_sum_r = torch.empty_like(p_sum_f)
        p_out_r = torch.empty_like(p_out_f)
        out_ref = torch.empty_like(out_fast)

        app = QuantAppendLauncherV2.from_ezkv(
            bridge,
            art,
            layer_idx=0,
            e8_cb_f32=e8_cb_t,
            page_table=pt,
            bufs=bufs_fast,
            max_seq_len=256,
            rope_cos=rcos,
            rope_sin=rsin,
        )
        dec = GqaDecodeLauncherV2.from_ezkv(
            bridge,
            art,
            layer_idx=0,
            page_table=pt,
            bufs=bufs_fast,
            e8_cb_f32=e8_cb_t,
            partial_max=p_max_f,
            partial_sum=p_sum_f,
            partial_out=p_out_f,
            out_f32=out_fast,
            n_q_heads=n_q,
            max_seq_len=256,
            page_cos=pcos,
            page_sin=psin,
            slot_cos=scos_t,
            slot_sin=ssin_t,
            nv_e8_lut_u32=lut_u32,
        )

        stream = int(torch.cuda.current_stream(dev).cuda_stream)
        app.launch(
            k_in.data_ptr(), v_in.data_ptr(), s_new=s_len, start_pos=0, b_sz=b_sz, stream_ptr=stream
        )
        dec.launch(
            q_ez.data_ptr(),
            q_raw.data_ptr(),
            seq_len=s_len,
            n_splits=n_splits,
            b_sz=b_sz,
            stream_ptr=stream,
        )

        bridge.launch_quant_append_v2(
            k_in,
            v_in,
            p_ez_k_t,
            None,
            e8_cb_t,
            pt,
            bufs_ref,
            spec,
            start_pos=0,
            stream_ptr=stream,
            mu_k_pre=mu_k_t,
            rope_cos=rcos,
            rope_sin=rsin,
        )
        bridge.launch_gqa_decode_v2(
            q_ez,
            pt,
            bufs_ref,
            e8_cb_t,
            p_max_r,
            p_sum_r,
            p_out_r,
            out_ref,
            spec,
            seq_len=s_len,
            n_q_heads=n_q,
            n_kv_heads=n_kv,
            n_splits=n_splits,
            inv_sqrt_d=1.0 / (hd**0.5),
            stream_ptr=stream,
            q_raw_bf16=q_raw,
            mu_k_pre=mu_k_t,
            page_cos=pcos,
            page_sin=psin,
            slot_cos=scos_t,
            slot_sin=ssin_t,
            nv_e8_lut_u32=lut_u32,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_fast).all()
        max_diff = float((out_fast - out_ref).abs().max().item())
        assert max_diff <= 1e-5
    finally:
        bridge.close()
