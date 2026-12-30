"""CPU-only (`0 B` GPU) parity & fail-closed tests for the C++20 llama.cpp/ggml KV adapter smoke binary."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ez_lattice.ezkv_codec import (
    EZKV_MAGIC,
    EZKV_VERSION,
    PROFILE_EZLATTICE2_64B,
    PROFILE_EZLATTICE3_96B,
    EzKvArtifact,
    EzKvHeader,
    write_ezkv_artifact,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIR = REPO_ROOT / "include"
ADAPTER_CPP = REPO_ROOT / "examples" / "ggml_kv_adapter_smoke.cpp"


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


def _compile_adapter_smoke(work_dir: Path) -> Path | None:
    out_bin = work_dir / (
        "ggml_kv_adapter_smoke.exe" if sys.platform == "win32" else "ggml_kv_adapter_smoke"
    )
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
                    "/fp:precise",
                    f"/I{INCLUDE_DIR}",
                    str(ADAPTER_CPP),
                    f"/Fe:{out_bin}",
                    f"/Fo:{work_dir / 'ggml_kv_adapter_smoke.obj'}",
                ],
                cwd=work_dir,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            if proc.returncode == 0 and out_bin.is_file():
                return out_bin
        vcvars = _find_vcvars64()
        if vcvars is not None:
            bat = work_dir / "build_adapter.cmd"
            log_path = work_dir / "build_adapter.log"
            env["VSCMD_SKIP_SENDTELEMETRY"] = "1"
            env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
            bat.write_text(
                f"@echo off\r\n"
                f'call "{vcvars}" >nul 2>&1 || exit /b %errorlevel%\r\n'
                f'cl /nologo /std:c++20 /O2 /W4 /EHsc /fp:precise /I"{INCLUDE_DIR}" '
                f'"{ADAPTER_CPP}" /Fo"{work_dir / "ggml_kv_adapter_smoke.obj"}" /Fe"{out_bin}"\r\n',
                encoding="utf-8",
            )
            with log_path.open("w", encoding="utf-8") as log_fp:
                proc = subprocess.run(
                    ["cmd.exe", "/d", "/c", str(bat)],
                    cwd=work_dir,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log_fp,
                    stderr=subprocess.STDOUT,
                    timeout=90,
                    check=False,
                )
            if proc.returncode == 0 and out_bin.is_file():
                return out_bin

    for compiler in ("g++", "clang++"):
        cxx = shutil.which(compiler)
        if cxx:
            proc = subprocess.run(
                [
                    cxx,
                    "-std=c++20",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Wpedantic",
                    "-ffp-contract=off",
                    f"-I{INCLUDE_DIR}",
                    str(ADAPTER_CPP),
                    "-o",
                    str(out_bin),
                ],
                cwd=work_dir,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            if proc.returncode == 0 and out_bin.is_file():
                return out_bin
    return None


@pytest.fixture(scope="module")
def adapter_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    work_dir = tmp_path_factory.mktemp("ezkv_ggml_adapter")
    binary = _compile_adapter_smoke(work_dir)
    if binary is None:
        pytest.skip("No C++20 compiler available in environment")
    return binary


def _make_sample_artifact(
    profile_id: int, head_dim: int = 128, ood_cap: float = 1.0
) -> EzKvArtifact:
    num_layers = 2
    num_kv_heads = 2
    p = head_dim // 2
    rng = np.random.default_rng(20261227 + profile_id)
    mu = rng.normal(0.0, 0.25, size=(num_layers, num_kv_heads, head_dim)).astype(np.float32)
    perm = np.zeros((num_layers, num_kv_heads, p), dtype=np.uint8)
    for l_idx in range(num_layers):
        for h_idx in range(num_kv_heads):
            perm[l_idx, h_idx] = rng.permutation(p).astype(np.uint8)
    top_pairs = np.full((num_layers, num_kv_heads), min(8, p), dtype=np.uint8)
    ood = np.full((num_layers, num_kv_heads), ood_cap, dtype=np.float32)
    hdr = EzKvHeader(
        magic=EZKV_MAGIC,
        version=EZKV_VERSION,
        profile_id=profile_id,
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        sink_tokens=4,
        recency_tokens=64,
        flags=0,
        model_sha256_prefix=b"\xab" * 16,
    )
    return EzKvArtifact(
        header=hdr,
        mu_k_pre=mu,
        perm_pairs=perm,
        top_pair_count=top_pairs,
        ood_cap_scale=ood,
    )


def _python_reference_step(
    art: EzKvArtifact, layer_idx: int, head_idx: int
) -> dict[str, float | bool]:
    d = art.header.head_dim
    p = d // 2
    k_raw = np.array([0.03125 * (i - (d // 2)) for i in range(d)], dtype=np.float32)
    k_c = k_raw - art.mu_k_pre[layer_idx, head_idx]
    perm_row = art.perm_pairs[layer_idx, head_idx]
    dim_perm = np.empty(d, dtype=np.int64)
    for j in range(p):
        r = int(perm_row[j])
        dim_perm[2 * j] = r
        dim_perm[2 * j + 1] = r + p
    k_perm = k_c[dim_perm]
    total_sq = float(np.sum(k_c.astype(np.float64) ** 2))
    top_dims = int(art.top_pair_count[layer_idx, head_idx]) * 2
    top_sq = float(np.sum(k_perm[:top_dims].astype(np.float64) ** 2))
    tail_sq = max(0.0, total_sq - top_sq)
    cap = float(art.ood_cap_scale[layer_idx, head_idx])
    checksum = float(np.sum(np.arange(1, d + 1, dtype=np.float64) * k_perm.astype(np.float64)))
    return {
        "centered_norm_sq": total_sq,
        "top_kept_norm_sq": top_sq,
        "pythagorean_tail_sq": tail_sq,
        "ood_triggered": tail_sq > (cap * cap),
        "first_permuted": float(k_perm[0]),
        "last_permuted": float(k_perm[-1]),
        "checksum": checksum,
    }


@pytest.mark.parametrize(
    ("profile_id", "expected_total_bytes", "expected_name", "ood_cap"),
    [
        (PROFILE_EZLATTICE2_64B, 64, "ezlattice2_64B", 1.0),
        (PROFILE_EZLATTICE3_96B, 96, "ezlattice3_96B", 100.0),
    ],
)
def test_ggml_adapter_parity_both_profiles(
    adapter_binary: Path,
    tmp_path: Path,
    profile_id: int,
    expected_total_bytes: int,
    expected_name: str,
    ood_cap: float,
) -> None:
    art = _make_sample_artifact(profile_id=profile_id, head_dim=128, ood_cap=ood_cap)
    ezkv_path = tmp_path / f"sample_p{profile_id}.ezkv"
    written_meta = write_ezkv_artifact(ezkv_path, art)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    proc = subprocess.run(
        [str(adapter_binary), "--verify-adapter", str(ezkv_path), "1", "1"],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"Adapter failed: {proc.stderr}"
    got = json.loads(proc.stdout.strip())
    ref = _python_reference_step(art, 1, 1)

    assert got["ok"] is True
    assert got["profile_id"] == profile_id
    assert got["profile_name"] == expected_name
    assert got["total_bytes"] == expected_total_bytes
    assert got["fp16_bytes"] == 512
    assert got["sha256_hex"] == written_meta["body_sha256"]
    assert got["ood_triggered"] is ref["ood_triggered"]
    for key in (
        "centered_norm_sq",
        "top_kept_norm_sq",
        "pythagorean_tail_sq",
        "first_permuted",
        "last_permuted",
        "checksum",
    ):
        assert abs(float(got[key]) - float(ref[key])) <= 1e-6, (
            f"Mismatch on {key}: {got[key]} vs {ref[key]}"
        )


def test_ggml_adapter_fail_closed_negative_controls(adapter_binary: Path, tmp_path: Path) -> None:
    """Hard negatives: corrupt SHA-256, non-canonical head_dim, and out-of-bounds head must fail closed."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"

    # 1. Corrupt trailing SHA-256 byte -> must fail closed with SHA-256 error
    art = _make_sample_artifact(profile_id=PROFILE_EZLATTICE2_64B, head_dim=128)
    bad_sha_path = tmp_path / "corrupt_sha.ezkv"
    write_ezkv_artifact(bad_sha_path, art)
    raw = bytearray(bad_sha_path.read_bytes())
    raw[-1] ^= 0xFF
    bad_sha_path.write_bytes(bytes(raw))
    r_sha = subprocess.run(
        [str(adapter_binary), "--verify-adapter", str(bad_sha_path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_sha.returncode == 1
    assert "SHA-256" in r_sha.stderr

    # 2. Non-canonical head_dim=64 rejected by canonical 128-dim profile budget gate
    art64 = _make_sample_artifact(profile_id=PROFILE_EZLATTICE2_64B, head_dim=64)
    d64_path = tmp_path / "head64.ezkv"
    write_ezkv_artifact(d64_path, art64)
    r_dim = subprocess.run(
        [str(adapter_binary), "--verify-adapter", str(d64_path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_dim.returncode == 1
    assert "head_dim == 128" in r_dim.stderr

    # 3. Out-of-bounds layer/head index fails closed
    valid_path = tmp_path / "valid.ezkv"
    write_ezkv_artifact(valid_path, art)
    r_oob = subprocess.run(
        [str(adapter_binary), "--verify-adapter", str(valid_path), "9", "0"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_oob.returncode == 1
    assert "bounds" in r_oob.stderr
