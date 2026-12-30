"""CPU-only (`0 B` GPU) cross-language `.ezkv` v1 parity tests: Python `ezkv_codec.py` <-> C++20 `ezkv_v1.hpp`."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ez_lattice.ezkv_codec import (
    EZKV_HEADER_SIZE,
    EZKV_MAGIC,
    EZKV_SHA256_SIZE,
    EZKV_VERSION,
    PROFILE_EZLATTICE2_64B,
    PROFILE_EZLATTICE3_96B,
    EzKvArtifact,
    EzKvHeader,
    load_ezkv_artifact,
    write_ezkv_artifact,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIR = REPO_ROOT / "include"

_DEFAULT_SPHERELUT_EZKV = REPO_ROOT.parent / "SphereLUT" / "results" / "v2_3" / "qwen3_0p6b.ezkv"
SPHERELUT_EZKV_PATH = Path(os.environ.get("EZLATTICE_SPHERELUT_EZKV", str(_DEFAULT_SPHERELUT_EZKV)))

_MINI_CLI_CPP = r"""#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "ez_lattice/ezkv_v1.hpp"

int main(int argc, char** argv) {
    if (argc != 3 || std::strcmp(argv[1], "--verify-ezkv") != 0) {
        std::cerr << "Usage: ezkv_cli --verify-ezkv <path>\n";
        return 2;
    }
    std::ifstream ifs(argv[2], std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::cerr << "FAIL: unable to open file\n";
        return 2;
    }
    const std::streamoff sz = ifs.tellg();
    if (sz < 0) return 2;
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(raw.data()), sz)) return 2;

    ez_lattice::ezkv::EzKvArtifactV1 art{};
    std::string err;
    if (!ez_lattice::ezkv::parse_ezkv_v1(raw, art, err)) {
        std::cerr << "FAIL: " << err << "\n";
        return 1;
    }

    const std::string hex = ez_lattice::ezkv::sha256_hex(art.sha256_digest);
    char mu_buf[64]{};
    std::snprintf(mu_buf, sizeof(mu_buf), "%.9g", static_cast<double>(art.mu_k_pre[0]));
    std::printf(
        "{\"profile_id\":%u,\"num_layers\":%u,\"num_kv_heads\":%u,\"head_dim\":%u,"
        "\"entry_bytes\":%llu,\"total_bytes\":%llu,\"sha256_hex\":\"%s\","
        "\"layer0_head0_top_pairs\":%u,\"layer0_head0_mu0\":%s,\"layer0_head0_perm0\":%u}\n",
        art.header.profile_id,
        art.header.num_layers,
        art.header.num_kv_heads,
        art.header.head_dim,
        static_cast<unsigned long long>(art.header.entry_bytes()),
        static_cast<unsigned long long>(raw.size()),
        hex.c_str(),
        static_cast<unsigned>(art.top_pair_count[0]),
        mu_buf,
        static_cast<unsigned>(art.perm_pairs[0]));
    return 0;
}
"""


def _cpuinfo_flags_linux() -> set[str]:
    if not sys.platform.startswith("linux"):
        return set()
    try:
        txt = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return set()
    flags: set[str] = set()
    for line in txt.splitlines():
        if line.startswith("flags") and ":" in line:
            flags.update(line.split(":", 1)[1].split())
    return flags


def _host_supports_avx512_gfni() -> bool:
    if os.environ.get("EZLATTICE_FORCE_NO_AVX512") == "1":
        return False
    if sys.platform.startswith("linux"):
        flags = _cpuinfo_flags_linux()
        return {"avx512f", "avx512bw", "avx512vl", "avx512vbmi", "gfni"}.issubset(flags)
    return True


def _host_supports_avx2() -> bool:
    if sys.platform.startswith("linux"):
        return "avx2" in _cpuinfo_flags_linux()
    return True


def _supports_verify_ezkv(cand: Path) -> bool:
    if not cand.is_file():
        return False
    src_paths = (
        INCLUDE_DIR / "ez_lattice" / "ezkv_v1.hpp",
        REPO_ROOT / "tests" / "cpp" / "test_ez_lattice.cpp",
    )
    cand_mtime = cand.stat().st_mtime
    for sp in src_paths:
        if sp.is_file() and cand_mtime < sp.stat().st_mtime:
            return False
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    proc = subprocess.run(
        [str(cand), "--verify-ezkv"],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=5,
        check=False,
    )
    return proc.returncode > 0 and "--verify-ezkv" in proc.stderr


def _find_prebuilt_cpp_binary() -> Path | None:
    env_bin = os.environ.get("EZLATTICE_EZKV_CLI_BIN")
    if env_bin:
        p = Path(env_bin)
        if _supports_verify_ezkv(p):
            return p

    ext = ".exe" if sys.platform == "win32" else ""
    exe_names_list: list[str] = []
    if _host_supports_avx512_gfni():
        exe_names_list.append(f"test_ez_lattice_avx512{ext}")
    if _host_supports_avx2():
        exe_names_list.append(f"test_ez_lattice_avx2{ext}")
    exe_names_list.append(f"test_ez_lattice_scalar{ext}")
    exe_names = tuple(exe_names_list)
    search_dirs = (
        REPO_ROOT / "build" / "cpp_w70",
        REPO_ROOT / "build" / "cpp_w70" / "Release",
        REPO_ROOT / "build" / "cpp",
        REPO_ROOT / "build" / "cpp" / "Release",
        REPO_ROOT / "build",
        REPO_ROOT / "build" / "Release",
    )
    for d in search_dirs:
        for name in exe_names:
            cand = d / name
            if _supports_verify_ezkv(cand):
                return cand
    return None


def _find_vcvars64() -> Path | None:
    if sys.platform != "win32":
        return None
    candidates = [
        Path(
            r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
        ),
        Path(
            r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
        ),
        Path(
            r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
        ),
        Path(
            r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
        ),
        Path(
            r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
        ),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _compile_mini_ezkv_cli(work_dir: Path) -> Path | None:
    src_path = work_dir / "ezkv_verify_cli.cpp"
    src_path.write_text(_MINI_CLI_CPP, encoding="utf-8", newline="\n")
    out_bin = work_dir / ("ezkv_verify_cli.exe" if sys.platform == "win32" else "ezkv_verify_cli")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"

    if sys.platform == "win32":
        cl_bin = shutil.which("cl.exe") or shutil.which("cl")
        if cl_bin:
            proc = subprocess.run(
                [
                    cl_bin,
                    "/nologo",
                    "/std:c++20",
                    "/O2",
                    "/W4",
                    "/EHsc",
                    f"/I{INCLUDE_DIR}",
                    str(src_path),
                    f"/Fo{work_dir / 'ezkv_verify_cli.obj'}",
                    f"/Fe{out_bin}",
                ],
                cwd=work_dir,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and out_bin.is_file():
                return out_bin
        vcvars = _find_vcvars64()
        if vcvars is not None:
            bat_path = work_dir / "build_ezkv_cli.cmd"
            bat_path.write_text(
                f"@echo off\r\n"
                f'call "{vcvars}" >nul || exit /b %errorlevel%\r\n'
                f'cl /nologo /std:c++20 /O2 /W4 /EHsc /I"{INCLUDE_DIR}" '
                f'"{src_path}" /Fo"{work_dir / "ezkv_verify_cli.obj"}" /Fe"{out_bin}"\r\n',
                encoding="utf-8",
            )
            proc = subprocess.run(
                ["cmd.exe", "/d", "/c", str(bat_path)],
                cwd=work_dir,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and out_bin.is_file():
                return out_bin

    for cxx in ("c++", "g++", "clang++"):
        cxx_bin = shutil.which(cxx)
        if not cxx_bin:
            continue
        proc = subprocess.run(
            [
                cxx_bin,
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Wpedantic",
                f"-I{INCLUDE_DIR}",
                str(src_path),
                "-o",
                str(out_bin),
            ],
            cwd=work_dir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and out_bin.is_file():
            return out_bin
    return None


@pytest.fixture(scope="module")
def ezkv_cpp_cli(tmp_path_factory: pytest.TempPathFactory) -> Path:
    prebuilt = _find_prebuilt_cpp_binary()
    if prebuilt is not None:
        return prebuilt
    compiled = _compile_mini_ezkv_cli(tmp_path_factory.mktemp("ezkv_cpp_parity"))
    if compiled is None:
        pytest.skip("No C++20 compiler or prebuilt test_ez_lattice binary available")
    return compiled


def _run_cpp_verify(cli_bin: Path, path: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    return subprocess.run(
        [str(cli_bin), "--verify-ezkv", str(path)],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def _make_sample_artifact(
    *,
    profile_id: int,
    head_dim: int,
    num_layers: int = 3,
    num_kv_heads: int = 4,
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


def _assert_cpp_matches_python(
    cli_bin: Path, ezkv_path: Path, py_art: EzKvArtifact
) -> dict[str, Any]:
    proc = _run_cpp_verify(cli_bin, ezkv_path)
    assert proc.returncode == 0, f"C++20 rejected valid .ezkv: {proc.stderr}"
    data: dict[str, Any] = json.loads(proc.stdout.strip())
    raw = ezkv_path.read_bytes()
    expected_body_sha = hashlib.sha256(raw[:-EZKV_SHA256_SIZE]).hexdigest()

    assert data["profile_id"] == py_art.header.profile_id
    assert data["num_layers"] == py_art.header.num_layers
    assert data["num_kv_heads"] == py_art.header.num_kv_heads
    assert data["head_dim"] == py_art.header.head_dim
    assert data["entry_bytes"] == py_art.header.entry_size
    assert data["total_bytes"] == py_art.header.expected_file_size == len(raw)
    assert data["sha256_hex"] == py_art.sha256_digest.hex() == expected_body_sha
    assert data["layer0_head0_top_pairs"] == int(py_art.top_pair_count[0, 0])
    assert np.float32(data["layer0_head0_mu0"]) == py_art.mu_k_pre[0, 0, 0]
    assert data["layer0_head0_perm0"] == int(py_art.perm_pairs[0, 0, 0])
    return data


@pytest.mark.parametrize("profile_id", [PROFILE_EZLATTICE2_64B, PROFILE_EZLATTICE3_96B])
@pytest.mark.parametrize("head_dim", [128, 64])
def test_ezkv_python_cpp_synthetic_bit_parity(
    ezkv_cpp_cli: Path,
    tmp_path: Path,
    profile_id: int,
    head_dim: int,
) -> None:
    art = _make_sample_artifact(
        profile_id=profile_id,
        head_dim=head_dim,
        seed=20261227 + profile_id * 1000 + head_dim,
    )
    out_path = tmp_path / f"parity_p{profile_id}_d{head_dim}.ezkv"
    write_ezkv_artifact(out_path, art)
    reloaded = load_ezkv_artifact(out_path)
    _assert_cpp_matches_python(ezkv_cpp_cli, out_path, reloaded)


@pytest.mark.parametrize("cap_val", [0.0, -0.0])
def test_ezkv_python_cpp_zero_ood_cap_scale_parity(
    ezkv_cpp_cli: Path,
    tmp_path: Path,
    cap_val: float,
) -> None:
    """Both Python and C++20 MUST accept finite non-negative `ood_cap_scale` (`0.0` / `-0.0`)."""
    art = _make_sample_artifact(
        profile_id=PROFILE_EZLATTICE2_64B,
        head_dim=64,
        num_layers=1,
        num_kv_heads=2,
        seed=20261228,
    )
    art.ood_cap_scale = np.full((1, 2), np.float32(cap_val), dtype=np.float32)
    tag = "neg0" if np.signbit(np.float32(cap_val)) else "pos0"
    out_path = tmp_path / f"zero_cap_{tag}.ezkv"
    write_ezkv_artifact(out_path, art)
    reloaded = load_ezkv_artifact(out_path)
    assert np.all(reloaded.ood_cap_scale == np.float32(0.0))
    _assert_cpp_matches_python(ezkv_cpp_cli, out_path, reloaded)


@pytest.mark.skipif(
    not SPHERELUT_EZKV_PATH.is_file(),
    reason="Optional sibling SphereLUT qwen3_0p6b.ezkv artifact not present in this environment",
)
def test_ezkv_python_cpp_readonly_spherelut_qwen3_parity(ezkv_cpp_cli: Path) -> None:
    py_art = load_ezkv_artifact(SPHERELUT_EZKV_PATH)
    data = _assert_cpp_matches_python(ezkv_cpp_cli, SPHERELUT_EZKV_PATH, py_art)
    assert data["profile_id"] == PROFILE_EZLATTICE2_64B
    assert data["num_layers"] == 28
    assert data["num_kv_heads"] == 8
    assert data["head_dim"] == 128
    assert data["entry_bytes"] == 581
    assert data["total_bytes"] == 130240
    assert data["sha256_hex"].startswith("69b8693c47ed1910")


def test_ezkv_python_cpp_fail_closed_negative_parity(
    ezkv_cpp_cli: Path,
    tmp_path: Path,
) -> None:
    art = _make_sample_artifact(
        profile_id=PROFILE_EZLATTICE2_64B,
        head_dim=64,
        num_layers=1,
        num_kv_heads=2,
        seed=9009,
    )
    good_raw = art.to_bytes()
    good_body = good_raw[:-EZKV_SHA256_SIZE]

    def _reseal(body: bytes) -> bytes:
        return body + hashlib.sha256(body).digest()

    bad_magic_body = bytearray(good_body)
    bad_magic_body[0:8] = b"BADMAGIC"

    tampered_sha = bytearray(good_raw)
    tampered_sha[-1] ^= 0x01

    tampered_payload = bytearray(good_raw)
    tampered_payload[EZKV_HEADER_SIZE + 3] ^= 0x80

    dup_perm_body = bytearray(good_body)
    perm_off = EZKV_HEADER_SIZE + (2 * 64 * 4)
    dup_perm_body[perm_off + 1] = dup_perm_body[perm_off]

    nan_mu_body = bytearray(good_body)
    struct.pack_into("<f", nan_mu_body, EZKV_HEADER_SIZE, float("nan"))

    neg_cap_body = bytearray(good_body)
    struct.pack_into("<f", neg_cap_body, len(neg_cap_body) - 4, -1.0)

    small_neg_cap_body = bytearray(good_body)
    struct.pack_into("<f", small_neg_cap_body, len(small_neg_cap_body) - 4, -0.001)

    nan_cap_body = bytearray(good_body)
    struct.pack_into("<f", nan_cap_body, len(nan_cap_body) - 4, float("nan"))

    inf_cap_body = bytearray(good_body)
    struct.pack_into("<f", inf_cap_body, len(inf_cap_body) - 4, float("inf"))

    neginf_cap_body = bytearray(good_body)
    struct.pack_into("<f", neginf_cap_body, len(neginf_cap_body) - 4, float("-inf"))

    nonzero_res_body = bytearray(good_body)
    nonzero_res_body[56] = 0x01

    hostile_cases: dict[str, tuple[bytes, str]] = {
        "truncated_header.ezkv": (good_raw[:32], "Truncated"),
        "truncated_payload.ezkv": (good_raw[:-10], r"SHA-256|payload size|Truncated"),
        "bad_magic.ezkv": (_reseal(bytes(bad_magic_body)), "magic"),
        "tampered_sha.ezkv": (bytes(tampered_sha), "SHA-256"),
        "tampered_payload.ezkv": (bytes(tampered_payload), "SHA-256"),
        "duplicate_perm.ezkv": (_reseal(bytes(dup_perm_body)), "bijection"),
        "nan_mu.ezkv": (_reseal(bytes(nan_mu_body)), "Non-finite"),
        "neg_cap.ezkv": (_reseal(bytes(neg_cap_body)), "Negative"),
        "small_neg_cap.ezkv": (_reseal(bytes(small_neg_cap_body)), "Negative"),
        "nan_cap.ezkv": (_reseal(bytes(nan_cap_body)), "Non-finite"),
        "inf_cap.ezkv": (_reseal(bytes(inf_cap_body)), "Non-finite"),
        "neginf_cap.ezkv": (_reseal(bytes(neginf_cap_body)), "Non-finite"),
        "nonzero_reserved.ezkv": (_reseal(bytes(nonzero_res_body)), "reserved"),
    }

    for fname, (payload, err_pattern) in hostile_cases.items():
        fp = tmp_path / fname
        fp.write_bytes(payload)
        with pytest.raises(ValueError, match=err_pattern):
            load_ezkv_artifact(fp)
        proc = _run_cpp_verify(ezkv_cpp_cli, fp)
        assert proc.returncode != 0, f"C++20 accepted hostile artifact {fname}!"


def test_ezkv_lean_spec_cpp_reference_parity_and_mutation_negative_control(
    ezkv_cpp_cli: Path,
    tmp_path: Path,
) -> None:
    """Diffo C3/A end-to-end parity: Lean 4 `EzKvInterop.lean` formal spec vs C++20 reference + mutation control."""
    import re

    lean_spec_path = REPO_ROOT / "proofs" / "lean" / "EzKvInterop.lean"
    assert lean_spec_path.is_file(), "Missing Lean formal spec EzKvInterop.lean"
    lean_spec = lean_spec_path.read_text(encoding="utf-8")

    # Parse formal constants directly from the verified Pure-Init Lean 4 model.
    m_hdr = re.search(r"def\s+ezkvHeaderBytes\s*:\s*Nat\s*:=\s*(\d+)", lean_spec)
    m_dig = re.search(r"def\s+ezkvDigestBytes\s*:\s*Nat\s*:=\s*(\d+)", lean_spec)
    assert m_hdr is not None
    assert m_dig is not None
    lean_header_bytes = int(m_hdr.group(1))
    lean_digest_bytes = int(m_dig.group(1))
    assert lean_header_bytes == EZKV_HEADER_SIZE == 64
    assert lean_digest_bytes == EZKV_SHA256_SIZE == 32

    # Accept cases: Lean model size formula (4*D + D/2 + 5) MUST match C++20 reference output.
    for profile_id, head_dim in (
        (PROFILE_EZLATTICE2_64B, 128),
        (PROFILE_EZLATTICE3_96B, 64),
    ):
        num_layers, num_kv_heads = 2, 3
        lean_entry_bytes = 4 * head_dim + (head_dim // 2) + 5
        lean_total_bytes = (
            lean_header_bytes + (num_layers * num_kv_heads * lean_entry_bytes) + lean_digest_bytes
        )

        art = _make_sample_artifact(
            profile_id=profile_id,
            head_dim=head_dim,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            seed=20267100 + profile_id * 10 + head_dim,
        )
        valid_path = tmp_path / f"lean_ref_accept_p{profile_id}_d{head_dim}.ezkv"
        write_ezkv_artifact(valid_path, art)

        c_out = _assert_cpp_matches_python(ezkv_cpp_cli, valid_path, load_ezkv_artifact(valid_path))
        assert c_out["entry_bytes"] == lean_entry_bytes
        assert c_out["total_bytes"] == lean_total_bytes

    # Mutation negative control (planted mutant): corrupting resealed top_pair_count > head_dim//2 MUST fail both sides.
    base_art = _make_sample_artifact(
        profile_id=PROFILE_EZLATTICE2_64B,
        head_dim=64,
        num_layers=1,
        num_kv_heads=1,
        seed=20267199,
    )
    raw_valid = base_art.to_bytes()
    body_mutant = bytearray(raw_valid[:-EZKV_SHA256_SIZE])
    top_pair_offset = EZKV_HEADER_SIZE + (64 * 4) + (64 // 2)
    body_mutant[top_pair_offset] = (64 // 2) + 1  # Exceeds Lean EzKvHeaderAligned pair bound
    mutant_bytes = bytes(body_mutant) + hashlib.sha256(bytes(body_mutant)).digest()

    mutant_path = tmp_path / "planted_mutant_top_pair_overflow.ezkv"
    mutant_path.write_bytes(mutant_bytes)

    drift_detected_py = False
    with pytest.raises(ValueError, match="top_pair_count"):
        load_ezkv_artifact(mutant_path)
    drift_detected_py = True
    c_mutant_proc = _run_cpp_verify(ezkv_cpp_cli, mutant_path)
    assert drift_detected_py is True
    assert c_mutant_proc.returncode != 0, (
        "C++20 reference must_fail on planted top_pair_count mutant!"
    )
