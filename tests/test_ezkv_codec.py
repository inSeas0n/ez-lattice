"""CPU-only unit & hard-negative tests for `.ezkv` v1 binary container interop."""

from __future__ import annotations

import hashlib
import os
import struct
from pathlib import Path

import numpy as np
import pytest

from ez_lattice.ezkv_codec import (
    EZKV_HEADER_SIZE,
    EZKV_HEADER_STRUCT,
    EZKV_MAGIC,
    EZKV_SHA256_SIZE,
    EZKV_VERSION,
    PROFILE_EZLATTICE2_64B,
    PROFILE_EZLATTICE3_96B,
    EzKvArtifact,
    EzKvHeader,
    build_identity_ezkv_artifact,
    ezkv_profile_bytes_per_head_token,
    load_ezkv_artifact,
    load_ezkv_header,
    verify_ezkv_roundtrip,
    write_ezkv_artifact,
)
from ez_lattice.kv_v2 import KvV2Calibration, from_ezkv, to_ezkv

_DEFAULT_SPHERELUT_EZKV = (
    Path(__file__).resolve().parent.parent.parent
    / "SphereLUT"
    / "results"
    / "v2_3"
    / "qwen3_0p6b.ezkv"
)
SPHERELUT_EZKV_PATH = Path(os.environ.get("EZLATTICE_SPHERELUT_EZKV", str(_DEFAULT_SPHERELUT_EZKV)))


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


# ---------------------------------------------------------------------------
# 1. Positive Round-Trip, Profile Accounting & `kv_v2` Interop Tests
# ---------------------------------------------------------------------------


def test_ezkv_disk_and_memory_roundtrip_profiles(tmp_path: Path) -> None:
    for profile_id, expected_total in (
        (PROFILE_EZLATTICE2_64B, 64),
        (PROFILE_EZLATTICE3_96B, 96),
    ):
        art = _make_sample_artifact(profile_id=profile_id, head_dim=128)
        out_path = tmp_path / f"sample_p{profile_id}.ezkv"

        meta = write_ezkv_artifact(out_path, art)
        assert out_path.is_file()
        assert meta["bytes"] == art.header.expected_file_size
        assert meta["profile_id"] == profile_id

        hdr = load_ezkv_header(out_path)
        assert hdr == art.header
        assert hdr.num_pairs == 64

        reloaded = load_ezkv_artifact(out_path, expected_model_sha256=bytes(range(16)))
        assert reloaded.header == art.header
        assert np.array_equal(reloaded.mu_k_pre, art.mu_k_pre)
        assert np.array_equal(reloaded.perm_pairs, art.perm_pairs)
        assert np.array_equal(reloaded.top_pair_count, art.top_pair_count)
        assert np.array_equal(reloaded.ood_cap_scale, art.ood_cap_scale)
        assert reloaded.to_bytes() == out_path.read_bytes()

        rt_mem = verify_ezkv_roundtrip(art)
        rt_disk = verify_ezkv_roundtrip(art, path=tmp_path / f"rt_p{profile_id}.ezkv")
        assert rt_mem["ok"]
        assert rt_mem["bit_exact"]
        assert rt_disk["ok"]
        assert rt_disk["file_sha256"] == rt_mem["file_sha256"]

        budget = art.profile_budget()
        assert budget["total_bytes"] == expected_total


def test_ezkv_aligned_general_head_dim_and_identity_builder(tmp_path: Path) -> None:
    for head_dim in (16, 64, 128):
        art = build_identity_ezkv_artifact(num_layers=2, num_kv_heads=2, head_dim=head_dim)
        rt = verify_ezkv_roundtrip(art, path=tmp_path / f"id_hd{head_dim}.ezkv")
        assert rt["ok"]
        assert (
            rt["bytes"] == EZKV_HEADER_SIZE + 2 * 2 * (9 * (head_dim // 2) + 5) + EZKV_SHA256_SIZE
        )

        dim_perm = art.expand_dim_permutation(0)
        assert dim_perm.shape == (2, head_dim)
        for hi in range(2):
            assert np.array_equal(np.sort(dim_perm[hi]), np.arange(head_dim))
            # Whole RoPE pairs (p, p + head_dim//2) remain strictly adjacent
            assert np.array_equal(
                dim_perm[hi, 1::2] - dim_perm[hi, 0::2], np.full(head_dim // 2, head_dim // 2)
            )


def test_kv_v2_from_ezkv_and_to_ezkv_interop(tmp_path: Path) -> None:
    art = _make_sample_artifact(
        profile_id=PROFILE_EZLATTICE2_64B, num_layers=2, num_kv_heads=4, head_dim=128
    )
    ezkv_path = tmp_path / "interop.ezkv"
    write_ezkv_artifact(ezkv_path, art)

    calib = from_ezkv(ezkv_path, expected_model_sha256=bytes(range(16)).hex())
    assert isinstance(calib, KvV2Calibration)
    assert calib.profile_id == PROFILE_EZLATTICE2_64B
    assert np.array_equal(calib.mu_k_pre, art.mu_k_pre)

    exported_path = tmp_path / "interop_reexport.ezkv"
    reexported = to_ezkv(calib, path=exported_path)
    assert exported_path.read_bytes() == ezkv_path.read_bytes()
    assert reexported.to_bytes() == calib.to_ezkv_bytes()

    # Exact byte accounting agreement between .ezkv profile and kv_v2 accounting
    acc = calib.exact_bytes_per_tok_head()
    assert acc["total_bytes"] == 64
    assert abs(acc["kv_v2_total_bytes"] - 64.0) < 1e-9

    # Profile 1 and 2 canonical checks
    p1 = ezkv_profile_bytes_per_head_token(PROFILE_EZLATTICE2_64B, 128)
    p2 = ezkv_profile_bytes_per_head_token(PROFILE_EZLATTICE3_96B, 128)
    assert p1["k_bytes"] == 31
    assert p1["v_bytes"] == 33
    assert p1["total_bytes"] == 64
    assert p2["k_bytes"] == 46
    assert p2["v_bytes"] == 50
    assert p2["total_bytes"] == 96


@pytest.mark.skipif(
    not SPHERELUT_EZKV_PATH.is_file(),
    reason="Optional sibling SphereLUT qwen3_0p6b.ezkv artifact not present in this environment",
)
def test_readonly_spherelut_qwen3_ezkv_bit_compatibility() -> None:
    raw = SPHERELUT_EZKV_PATH.read_bytes()
    hdr = load_ezkv_header(SPHERELUT_EZKV_PATH)
    assert hdr.magic == EZKV_MAGIC
    assert hdr.version == EZKV_VERSION
    assert hdr.profile_id == PROFILE_EZLATTICE2_64B
    assert hdr.num_layers == 28
    assert hdr.num_kv_heads == 8
    assert hdr.head_dim == 128
    assert hdr.expected_file_size == len(raw) == 130240

    art = load_ezkv_artifact(SPHERELUT_EZKV_PATH)
    assert art.to_bytes() == raw
    assert art.sha256_digest == raw[-EZKV_SHA256_SIZE:]

    rt = verify_ezkv_roundtrip(art)
    assert rt["ok"]
    assert rt["bit_exact"]
    assert rt["bytes"] == 130240

    calib = from_ezkv(SPHERELUT_EZKV_PATH)
    assert calib.to_ezkv_bytes() == raw


# ---------------------------------------------------------------------------
# 2. Hard-Negative Fail-Closed Tests (MUST Raise `ValueError`)
# ---------------------------------------------------------------------------


def test_hard_negative_truncated_header_and_payload(tmp_path: Path) -> None:
    art = _make_sample_artifact(num_layers=1, num_kv_heads=1, head_dim=16)
    raw = art.to_bytes()

    for cut in (0, 7, 32, EZKV_HEADER_SIZE - 1):
        with pytest.raises(ValueError, match="Truncated"):
            load_ezkv_header(raw[:cut])
        with pytest.raises(ValueError, match="Truncated"):
            load_ezkv_artifact(raw[:cut])

    # File truncated inside payload (between header and full size)
    trunc_path = tmp_path / "truncated.ezkv"
    trunc_path.write_bytes(raw[:-10])
    with pytest.raises(ValueError, match=r"SHA-256|payload size|Truncated"):
        load_ezkv_artifact(trunc_path)

    # Header-only bytes (< header + sha256)
    with pytest.raises(ValueError, match="Truncated"):
        load_ezkv_artifact(raw[:EZKV_HEADER_SIZE])


def test_hard_negative_bad_magic_and_version() -> None:
    art = _make_sample_artifact(num_layers=1, num_kv_heads=1, head_dim=16)
    body = bytearray(art.to_bytes()[:-EZKV_SHA256_SIZE])

    bad_magic_body = bytearray(body)
    bad_magic_body[0:8] = b"BADMAGIC"
    bad_magic_blob = _reseal_blob(bytes(bad_magic_body))
    with pytest.raises(ValueError, match="magic"):
        load_ezkv_header(bad_magic_blob)
    with pytest.raises(ValueError, match="magic"):
        load_ezkv_artifact(bad_magic_blob)

    bad_ver_body = bytearray(body)
    struct.pack_into("<I", bad_ver_body, 8, 99)
    bad_ver_blob = _reseal_blob(bytes(bad_ver_body))
    with pytest.raises(ValueError, match="version"):
        load_ezkv_header(bad_ver_blob)
    with pytest.raises(ValueError, match="version"):
        load_ezkv_artifact(bad_ver_blob)


def test_hard_negative_odd_head_dim_rejected() -> None:
    for bad_hd in (0, 1, 63, 127, 129, 514):
        bad_hdr = EzKvHeader(
            magic=EZKV_MAGIC,
            version=EZKV_VERSION,
            profile_id=PROFILE_EZLATTICE2_64B,
            num_layers=1,
            num_kv_heads=1,
            head_dim=bad_hd,
            sink_tokens=4,
            recency_tokens=64,
            flags=0,
            model_sha256_prefix=b"\x00" * 16,
        )
        with pytest.raises(ValueError, match="head_dim"):
            bad_hdr.validate()

    # Raw binary header patched with odd head_dim=127 and valid resealed SHA-256 MUST fail closed
    raw_odd_hdr = EZKV_HEADER_STRUCT.pack(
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
    odd_blob = _reseal_blob(raw_odd_hdr + b"\x00" * 600)
    with pytest.raises(ValueError, match="head_dim"):
        load_ezkv_header(odd_blob)
    with pytest.raises(ValueError, match="head_dim"):
        load_ezkv_artifact(odd_blob)


def test_hard_negative_nan_and_inf_scales_and_means(tmp_path: Path) -> None:
    for bad_val in (float("nan"), float("inf"), float("-inf"), -1.0):
        art = _make_sample_artifact(num_layers=1, num_kv_heads=2, head_dim=16)
        art.ood_cap_scale[0, 1] = np.float32(bad_val)
        with pytest.raises(ValueError, match=r"Non-finite|Negative"):
            art.validate()
        with pytest.raises(ValueError, match=r"Non-finite|Negative"):
            write_ezkv_artifact(tmp_path / "should_not_exist.ezkv", art)
        assert not (tmp_path / "should_not_exist.ezkv").exists()

    # Even if a hostile binary container has a valid SHA-256 over NaN/Inf payload, loader MUST reject!
    clean = _make_sample_artifact(num_layers=1, num_kv_heads=2, head_dim=16)
    raw = bytearray(clean.to_bytes())
    body = bytearray(raw[:-EZKV_SHA256_SIZE])
    # Last 8 bytes of body are ood_cap_scale (2 float32 values)
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        poisoned = bytearray(body)
        struct.pack_into("<f", poisoned, len(poisoned) - 4, bad_val)
        with pytest.raises(ValueError, match="Non-finite"):
            load_ezkv_artifact(_reseal_blob(bytes(poisoned)))

        # Also poison mu_k_pre[0, 0, 0] right after 64-byte header
        poisoned_mu = bytearray(body)
        struct.pack_into("<f", poisoned_mu, EZKV_HEADER_SIZE, bad_val)
        with pytest.raises(ValueError, match="Non-finite"):
            load_ezkv_artifact(_reseal_blob(bytes(poisoned_mu)))


def test_hard_negative_tampered_sha256_and_model_binding() -> None:
    art = _make_sample_artifact(num_layers=2, num_kv_heads=2, head_dim=16)
    raw = bytearray(art.to_bytes())

    # Flip 1 bit in trailing SHA-256 digest
    tampered_digest = bytearray(raw)
    tampered_digest[-1] ^= 0x01
    with pytest.raises(ValueError, match="SHA-256"):
        load_ezkv_artifact(bytes(tampered_digest))

    # Flip 1 bit in payload without updating SHA-256
    tampered_payload = bytearray(raw)
    tampered_payload[EZKV_HEADER_SIZE + 3] ^= 0x80
    with pytest.raises(ValueError, match="SHA-256"):
        load_ezkv_artifact(bytes(tampered_payload))

    # Wrong model SHA-256 binding prefix
    with pytest.raises(ValueError, match="binding mismatch"):
        load_ezkv_artifact(bytes(raw), expected_model_sha256=b"\xff" * 16)

    # Non-bijective perm_pairs (duplicate pair index) with resealed SHA-256 MUST fail closed
    body = bytearray(raw[:-EZKV_SHA256_SIZE])
    perm_off = EZKV_HEADER_SIZE + (2 * 2 * 16 * 4)
    body[perm_off + 1] = body[perm_off]
    with pytest.raises(ValueError, match="bijection"):
        load_ezkv_artifact(_reseal_blob(bytes(body)))


def test_hard_negative_uint8_wraparound_fail_closed(tmp_path: Path) -> None:
    # 1. head_dim=512 (half=256) with top_pair_count=256 MUST fail closed (never wrap 256 -> 0)
    hdr_512 = EzKvHeader(
        magic=EZKV_MAGIC,
        version=EZKV_VERSION,
        profile_id=PROFILE_EZLATTICE2_64B,
        num_layers=1,
        num_kv_heads=1,
        head_dim=512,
        sink_tokens=4,
        recency_tokens=64,
        flags=0,
        model_sha256_prefix=b"\x00" * 16,
    )
    art_512_bad = EzKvArtifact(
        header=hdr_512,
        mu_k_pre=np.zeros((1, 1, 512), dtype=np.float32),
        perm_pairs=np.arange(256, dtype=np.uint8).reshape(1, 1, 256),
        top_pair_count=np.array([[256]], dtype=np.int64),
        ood_cap_scale=np.array([[100.0]], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="top_pair_count"):
        art_512_bad.validate()
    with pytest.raises(ValueError, match="top_pair_count"):
        verify_ezkv_roundtrip(art_512_bad)
    with pytest.raises(ValueError, match="top_pair_count"):
        write_ezkv_artifact(tmp_path / "wrap_512.ezkv", art_512_bad)
    assert not (tmp_path / "wrap_512.ezkv").exists()

    # Valid boundary: head_dim=512 with top_pair_count=255 succeeds bit-exactly
    art_512_ok = build_identity_ezkv_artifact(
        num_layers=1, num_kv_heads=1, head_dim=512, top_pairs=255
    )
    rt_512 = verify_ezkv_roundtrip(art_512_ok)
    assert rt_512["ok"]
    assert rt_512["bit_exact"]

    # 2. build_identity_ezkv_artifact rejects negative and > min(half, 255) top_pairs with ValueError
    with pytest.raises(ValueError, match="top_pairs"):
        build_identity_ezkv_artifact(num_layers=1, num_kv_heads=1, head_dim=128, top_pairs=-1)
    with pytest.raises(ValueError, match="top_pairs"):
        build_identity_ezkv_artifact(num_layers=1, num_kv_heads=1, head_dim=512, top_pairs=256)

    # 3. KvV2Calibration.to_ezkv() MUST reject mod-256 wraparound in perm_pairs & top_pair_count
    calib_bad_perm = KvV2Calibration(
        profile_id=PROFILE_EZLATTICE2_64B,
        num_layers=1,
        num_kv_heads=1,
        head_dim=8,
        mu_k_pre=np.zeros((1, 1, 8), dtype=np.float32),
        perm_pairs=np.array([[[0, 1, 2, 259]]], dtype=np.int64),
        top_pair_count=np.array([[2]], dtype=np.int64),
        ood_cap_scale=np.array([[10.0]], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="perm_pairs"):
        calib_bad_perm.to_ezkv()

    calib_bad_top = KvV2Calibration(
        profile_id=PROFILE_EZLATTICE2_64B,
        num_layers=1,
        num_kv_heads=1,
        head_dim=8,
        mu_k_pre=np.zeros((1, 1, 8), dtype=np.float32),
        perm_pairs=np.array([[[0, 1, 2, 3]]], dtype=np.int64),
        top_pair_count=np.array([[257]], dtype=np.int64),
        ood_cap_scale=np.array([[10.0]], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="top_pair_count"):
        calib_bad_top.to_ezkv()
