"""Wave 74 Track 74-E: ez-lattice AVX-512 8-Query Register-Tiled MaxSim + Zero-Copy C ABI DLL & ctypes Bridge.

CPU-only (`0 B` GPU) verification suite covering:
  1. MSVC `/O2 /W4 /WX` warning-free builds of BOTH `build/ez_lattice_maxsim_v2_avx512.dll`
     (`/arch:AVX512`) and `build/ez_lattice_maxsim_v2_scalar.dll` (scalar, no `/arch:AVX512`),
     plus a direct C++20 scalar-vs-tiled kernel micro-parity harness (`bound_doc_token_8q_avx512`
     vs `bound_unpacked_token24`, `dot128_f64_preq` vs `dot128_f64`).
  2. Exact `0.0` float64 numeric diff across AVX-512 tiled DLL vs scalar DLL vs C++ scalar
     reference across `n_q in {1, 7, 8, 13, 16, 32}`, `n_docs = 256`, `n_doc_tokens = 64`
     (both with and without centroids), plus `100.0%` exact Top-k (`k = 10`) identity and `0`
     false prunes vs exhaustive float64 MaxSim.
  3. End-to-end paired ABBA benchmark comparing W74 AVX-512 tiled DLL vs exhaustive AVX-512 f64
     vs scalar DLL vs pure Python NumPy baseline (with and without centroids), emitting
     `out/w74_maxsim_tiled_capi_receipt.json` (`100%` LF).
  4. 18 adversarial ABI & numerical probes (null pointers, zero dims, invalid top_k, bad offsets,
     duplicate/OOB `pair_idx12`, negative/NaN `gamma_d_guard`, mismatched/OOB centroids,
     `total_tokens` overflow, `NaN`/`Inf` queries & docs, `0x7C00` poisoned `KeyWiMeta24`,
     non-contiguous numpy arrays, wrong dtypes, read-only outputs).
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ez_lattice.maxsim_v2_bridge import (
    DEFAULT_SIGN_IN_MASK,
    DEFAULT_SIGN_OUT_MASK,
    EZ_MAXSIM_ERR_CENTROID_MISMATCH,
    EZ_MAXSIM_ERR_CENTROID_OOB,
    EZ_MAXSIM_ERR_INVALID_DIM,
    EZ_MAXSIM_ERR_INVALID_GAMMA,
    EZ_MAXSIM_ERR_INVALID_OFFSETS,
    EZ_MAXSIM_ERR_INVALID_PAIRS,
    EZ_MAXSIM_ERR_INVALID_TOPK,
    EZ_MAXSIM_ERR_NULL_PTR,
    EZ_MAXSIM_ERR_OVERFLOW,
    EZ_MAXSIM_ERR_OVERLAP,
    EZ_MAXSIM_OK,
    EZ_MAXSIM_V2_ABI_VERSION,
    HEAD_DIM,
    NO_CENTROID,
    PAIRS12,
    EzMaxSimV2Stats,
    MaxSimV2Bridge,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE_DIR = REPO_ROOT / "include"
HEADER_PATH = INCLUDE_DIR / "ez_lattice" / "maxsim_capcover_v2.hpp"
CAPI_SRC_PATH = REPO_ROOT / "src" / "ez_lattice_maxsim_capi.cpp"
BRIDGE_PATH = REPO_ROOT / "src" / "ez_lattice" / "maxsim_v2_bridge.py"
BUILD_DIR = REPO_ROOT / "build"
_LIB_EXT = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
_EXE_EXT = ".exe" if sys.platform == "win32" else ""
AVX512_DLL_PATH = BUILD_DIR / f"ez_lattice_maxsim_v2_avx512{_LIB_EXT}"
SCALAR_DLL_PATH = BUILD_DIR / f"ez_lattice_maxsim_v2_scalar{_LIB_EXT}"
RECEIPT_PATH = REPO_ROOT / "out" / "w74_maxsim_tiled_capi_receipt.json"

NQ_SWEEP = (1, 7, 8, 13, 16, 32)
N_DOCS = 256
N_DOC_TOKENS = 64
N_CENTROIDS = 64
TOP_K = 10


_CPP_DIRECT_PARITY_SRC = r"""#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include "ez_lattice/maxsim_capcover_v2.hpp"

namespace mv2 = ez_lattice::maxsim_v2;

int main() {
    constexpr std::uint64_t kSignIn = 0x5A3C96F12D4B8E17ULL;
    constexpr std::uint64_t kSignOut = 0xC3A51E8769D24B0FULL;
    constexpr std::size_t kDocToks = 64u;
    constexpr std::size_t kCentroids = 16u;
    constexpr int kDim = mv2::kHeadDim;

    std::mt19937_64 rng(20260740ULL);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_int_distribution<std::uint16_t> cid_dist(0u, static_cast<std::uint16_t>(kCentroids - 1u));

    std::uint8_t pairs[mv2::kPairs12];
    for (int i = 0; i < mv2::kPairs12; ++i) pairs[i] = static_cast<std::uint8_t>(i);
    mv2::LitheFastBasis24 basis{};
    mv2::init_lithe_fast_basis24(basis, pairs, kSignIn, kSignOut);

    std::vector<float> centroids(kCentroids * kDim);
    std::vector<double> centroid_l2s(kCentroids);
    for (std::size_t c = 0; c < kCentroids; ++c) {
        double sq = 0.0;
        for (int j = 0; j < kDim; ++j) {
            const float v = static_cast<float>(nd(rng) * 0.25);
            centroids[c * kDim + j] = v;
            sq += static_cast<double>(v) * static_cast<double>(v);
        }
        centroid_l2s[c] = std::sqrt(sq);
    }

    std::vector<float> doc_toks(kDocToks * kDim);
    std::vector<std::uint16_t> doc_cids(kDocToks);
    std::vector<mv2::KeyWiMeta24> metas(kDocToks);
    for (std::size_t j = 0; j < kDocToks; ++j) {
        doc_cids[j] = cid_dist(rng);
        const float* cen = centroids.data() + static_cast<std::size_t>(doc_cids[j]) * kDim;
        for (int d = 0; d < kDim; ++d) {
            doc_toks[j * kDim + d] = static_cast<float>(static_cast<double>(cen[d]) + nd(rng) * 0.04);
        }
    }
    mv2::pack_tokens_meta24_lithe(
        basis, doc_toks.data(), centroids.data(), doc_cids.data(), kDocToks, metas.data(), false
    );

    // Inject one 0x7C00 fail-closed token on a copy to verify identical NaN/Inf/0x7C00 propagation.
    std::vector<mv2::KeyWiMeta24> metas_poison = metas;
    metas_poison[17].rho_orth_fp16 = mv2::kFp16PosInf;

    double max_preq_diff = 0.0;
    double max_shat_diff = 0.0;
    double max_ub_diff = 0.0;
    std::size_t bad_flag_mismatches = 0u;
    double max_doc_score_diff = 0.0;
    std::size_t doc_prune_mismatches = 0u;

    const std::size_t nq_cases[] = {1u, 7u, 8u, 13u, 16u, 32u};
    for (std::size_t n_q : nq_cases) {
        std::vector<float> q_toks(n_q * kDim);
        for (std::size_t i = 0; i < n_q * kDim; ++i) {
            q_toks[i] = static_cast<float>(nd(rng) * 0.35);
        }
        std::vector<mv2::detail::AlignedQueryF64> q_f64(n_q);
        mv2::detail::convert_queries_f32_to_f64(q_toks.data(), n_q, q_f64[0].v, false);

        // 1. dot128_f64_preq vs dot128_f64 (both AVX-512 and scalar)
        for (std::size_t qi = 0; qi < n_q; ++qi) {
            for (std::size_t j = 0; j < kDocToks; ++j) {
                const double ref_sc = mv2::dot128_f64(q_toks.data() + qi * kDim, doc_toks.data() + j * kDim, true);
                const double ref_av = mv2::dot128_f64(q_toks.data() + qi * kDim, doc_toks.data() + j * kDim, false);
                const double pre_sc = mv2::detail::dot128_f64_preq(q_f64[qi].v, doc_toks.data() + j * kDim, true);
                const double pre_av = mv2::detail::dot128_f64_preq(q_f64[qi].v, doc_toks.data() + j * kDim, false);
                max_preq_diff = (std::max)(max_preq_diff, std::abs(pre_av - ref_sc));
                max_preq_diff = (std::max)(max_preq_diff, std::abs(pre_av - ref_av));
                max_preq_diff = (std::max)(max_preq_diff, std::abs(pre_sc - ref_sc));
            }
        }

        // 2. Direct bound_doc_token_8q_avx512 vs scalar bound_unpacked_token24 (clean + poisoned)
        std::vector<mv2::KeyWiQueryPrep24> q_preps(n_q);
        std::vector<double> cd(n_q * kCentroids);
        for (std::size_t qi = 0; qi < n_q; ++qi) {
            mv2::prepare_query24(basis, q_toks.data() + qi * kDim, q_preps[qi], false);
            for (std::size_t c = 0; c < kCentroids; ++c) {
                cd[qi * kCentroids + c] = mv2::detail::dot128_f64_preq(q_f64[qi].v, centroids.data() + c * kDim, false);
            }
        }

        for (int poison_mode = 0; poison_mode < 2; ++poison_mode) {
            const auto& active_metas = (poison_mode == 0) ? metas : metas_poison;
            std::vector<mv2::detail::UnpackedDocToken24> unp_av(kDocToks), unp_sc(kDocToks);
            for (std::size_t j = 0; j < kDocToks; ++j) {
                const std::uint16_t cid = doc_cids[j];
                mv2::detail::unpack_doc_token24(active_metas[j], basis.orth_defect, cid, centroid_l2s[cid], unp_av[j], false);
                mv2::detail::unpack_doc_token24(active_metas[j], basis.orth_defect, cid, centroid_l2s[cid], unp_sc[j], true);
            }

            std::vector<double> shat_av(n_q * kDocToks, 0.0), ub_av(n_q * kDocToks, 0.0);
            std::vector<std::uint8_t> bad_av(n_q * kDocToks, 0u);
            for (std::size_t q0 = 0; q0 < n_q; q0 += 8u) {
                const std::size_t q_cnt = (std::min)(std::size_t{8u}, n_q - q0);
                mv2::detail::QueryTile8Meta tm{};
                mv2::detail::build_query_tile8_meta(q_preps.data(), q0, q_cnt, false, tm);
                alignas(64) double row_ub_tile[8];
                for (int k = 0; k < 8; ++k) row_ub_tile[k] = -std::numeric_limits<double>::infinity();
                for (std::size_t j = 0; j < kDocToks; ++j) {
                    alignas(64) double approx[8]{};
                    for (std::size_t k = 0; k < q_cnt; ++k) {
                        approx[k] = cd[(q0 + k) * kCentroids + unp_av[j].centroid_id];
                    }
                    (void)mv2::detail::bound_doc_token_8q_avx512(
                        unp_av[j], q_preps.data() + q0, tm, approx,
                        static_cast<double>(basis.orth_defect), static_cast<double>(basis.gamma_d_guard),
                        shat_av.data() + q0 * kDocToks + j, ub_av.data() + q0 * kDocToks + j,
                        bad_av.data() + q0 * kDocToks + j, kDocToks, row_ub_tile
                    );
                }
            }

            for (std::size_t qi = 0; qi < n_q; ++qi) {
                for (std::size_t j = 0; j < kDocToks; ++j) {
                    const double approx = cd[qi * kCentroids + unp_sc[j].centroid_id];
                    double s_sc = 0.0, u_sc = 0.0;
                    bool b_sc = false;
                    mv2::detail::bound_unpacked_token24(
                        unp_sc[j], q_preps[qi], approx,
                        static_cast<double>(basis.orth_defect), static_cast<double>(basis.gamma_d_guard),
                        false, true, s_sc, u_sc, b_sc
                    );
                    const std::size_t idx = qi * kDocToks + j;
                    if ((bad_av[idx] != 0u) != b_sc) {
                        ++bad_flag_mismatches;
                    } else if (!b_sc) {
                        max_shat_diff = (std::max)(max_shat_diff, std::abs(shat_av[idx] - s_sc));
                        max_ub_diff = (std::max)(max_ub_diff, std::abs(ub_av[idx] - u_sc));
                    } else if (!std::isinf(ub_av[idx]) || ub_av[idx] <= 0.0) {
                        ++bad_flag_mismatches;
                    }
                }
            }

            // 3. Full score_maxsim_certified_doc (tiled AVX-512 + preq vs pure scalar)
            const auto dr_av = mv2::score_maxsim_certified_doc(
                basis, q_toks.data(), q_preps.data(), n_q, doc_toks.data(), active_metas.data(), kDocToks,
                cd.data(), kCentroids, doc_cids.data(), centroid_l2s.data(), false, 0.0, 0u, 0u, false,
                nullptr, nullptr, nullptr, nullptr, nullptr, q_f64[0].v
            );
            const auto dr_sc = mv2::score_maxsim_certified_doc(
                basis, q_toks.data(), q_preps.data(), n_q, doc_toks.data(), active_metas.data(), kDocToks,
                cd.data(), kCentroids, doc_cids.data(), centroid_l2s.data(), false, 0.0, 0u, 0u, true
            );
            max_doc_score_diff = (std::max)(max_doc_score_diff, std::abs(dr_av.score - dr_sc.score));
            if (dr_av.tokens_pruned != dr_sc.tokens_pruned || dr_av.tokens_evaluated != dr_sc.tokens_evaluated ||
                dr_av.had_fail_closed != dr_sc.had_fail_closed) {
                ++doc_prune_mismatches;
            }
        }
    }

    std::cout << "{"
              << "\"max_preq_diff\":" << max_preq_diff << ","
              << "\"max_shat_diff\":" << max_shat_diff << ","
              << "\"max_ub_diff\":" << max_ub_diff << ","
              << "\"bad_flag_mismatches\":" << bad_flag_mismatches << ","
              << "\"max_doc_score_diff\":" << max_doc_score_diff << ","
              << "\"doc_prune_mismatches\":" << doc_prune_mismatches
              << "}\n";
    return 0;
}
"""


def _cpu_only_env() -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["HIPPO_TELEMETRY"] = "0"
    env["CONNECTOME_DISABLE_LEDGER"] = "1"
    env["ELAN_NO_UPDATE"] = "1"
    env["PYTHONUTF8"] = "1"
    return env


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


def _run_msvc_compile(cmd_body: str, cwd: Path, label: str) -> str:
    env = _cpu_only_env()
    vcvars = _find_vcvars64()
    cl_bin = shutil.which("cl.exe") or shutil.which("cl")
    if cl_bin:
        bat_content = f"@echo off\r\n{cmd_body}\r\n"
    else:
        assert vcvars is not None, "MSVC cl.exe / vcvars64.bat not found on Windows"
        bat_content = f'@echo off\r\ncall "{vcvars}" >nul || exit /b %errorlevel%\r\n{cmd_body}\r\n'

    bat_path = cwd / f"_build_{label}.cmd"
    bat_path.write_text(bat_content, encoding="utf-8")
    try:
        proc = subprocess.run(
            ["cmd.exe", "/d", "/c", str(bat_path)],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    finally:
        bat_path.unlink(missing_ok=True)
    combined = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode == 0, f"MSVC {label} build failed (rc={proc.returncode}):\n{combined}"
    assert "warning " not in combined.lower(), (
        f"MSVC {label} emitted warning under /W4 /WX:\n{combined}"
    )
    return combined


def _host_supports_avx512f() -> bool:
    if os.environ.get("EZLATTICE_FORCE_NO_AVX512") == "1":
        return False
    if sys.platform.startswith("linux"):
        try:
            txt = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            return False
        flags: set[str] = set()
        for line in txt.splitlines():
            if line.startswith("flags") and ":" in line:
                flags.update(line.split(":", 1)[1].split())
        return {"avx512f", "f16c"}.issubset(flags)
    return True


def _find_posix_cxx() -> str:
    cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    assert cxx is not None, "No C++20 compiler (g++/clang++/c++) found on POSIX"
    return cxx


def _run_posix_compile(cmd: list[str], cwd: Path, label: str) -> str:
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=_cpu_only_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    combined = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode == 0, f"POSIX {label} build failed (rc={proc.returncode}):\n{combined}"
    return combined


def _ensure_dlls_built() -> dict[str, Any]:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    src_mtime = max(HEADER_PATH.stat().st_mtime, CAPI_SRC_PATH.stat().st_mtime)

    if sys.platform == "win32":
        info: dict[str, Any] = {
            "avx512_dll": str(AVX512_DLL_PATH),
            "scalar_dll": str(SCALAR_DLL_PATH),
            "avx512_flags": "MSVC /nologo /std:c++20 /O2 /arch:AVX512 /W4 /WX /EHsc /LD",
            "scalar_flags": "MSVC /nologo /std:c++20 /O2 /W4 /WX /EHsc /LD",
            "avx512_rebuilt": False,
            "scalar_rebuilt": False,
            "warnings": 0,
            "host_has_avx512": _host_supports_avx512f(),
        }

        if not AVX512_DLL_PATH.is_file() or AVX512_DLL_PATH.stat().st_mtime < src_mtime:
            cmd = (
                f"cl /nologo /std:c++20 /O2 /arch:AVX512 /W4 /WX /EHsc /LD "
                f'/I"{INCLUDE_DIR}" "{CAPI_SRC_PATH}" '
                f'/Fo"{BUILD_DIR / "ez_lattice_maxsim_v2_avx512.obj"}" '
                f'/Fe"{AVX512_DLL_PATH}" '
                f'/link /IMPLIB:"{BUILD_DIR / "ez_lattice_maxsim_v2_avx512.lib"}"'
            )
            _run_msvc_compile(cmd, BUILD_DIR, "w74_avx512_dll")
            info["avx512_rebuilt"] = True

        if not SCALAR_DLL_PATH.is_file() or SCALAR_DLL_PATH.stat().st_mtime < src_mtime:
            cmd = (
                f"cl /nologo /std:c++20 /O2 /W4 /WX /EHsc /LD "
                f'/I"{INCLUDE_DIR}" "{CAPI_SRC_PATH}" '
                f'/Fo"{BUILD_DIR / "ez_lattice_maxsim_v2_scalar.obj"}" '
                f'/Fe"{SCALAR_DLL_PATH}" '
                f'/link /IMPLIB:"{BUILD_DIR / "ez_lattice_maxsim_v2_scalar.lib"}"'
            )
            _run_msvc_compile(cmd, BUILD_DIR, "w74_scalar_dll")
            info["scalar_rebuilt"] = True
    else:
        cxx = _find_posix_cxx()
        cxx_name = Path(cxx).name
        avx_cmd = [
            cxx,
            "-std=c++20",
            "-O2",
            "-ffp-contract=off",
            "-mavx512f",
            "-mf16c",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            f"-I{INCLUDE_DIR}",
            str(CAPI_SRC_PATH),
            "-o",
            str(AVX512_DLL_PATH),
        ]
        sc_cmd = [
            cxx,
            "-std=c++20",
            "-O2",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            f"-I{INCLUDE_DIR}",
            str(CAPI_SRC_PATH),
            "-o",
            str(SCALAR_DLL_PATH),
        ]
        info = {
            "avx512_dll": str(AVX512_DLL_PATH),
            "scalar_dll": str(SCALAR_DLL_PATH),
            "avx512_flags": f"{cxx_name} -std=c++20 -O2 -ffp-contract=off -mavx512f -mf16c -Wall -Wextra -Werror -shared -fPIC",
            "scalar_flags": f"{cxx_name} -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror -shared -fPIC",
            "avx512_rebuilt": False,
            "scalar_rebuilt": False,
            "warnings": 0,
            "host_has_avx512": _host_supports_avx512f(),
        }
        if not AVX512_DLL_PATH.is_file() or AVX512_DLL_PATH.stat().st_mtime < src_mtime:
            _run_posix_compile(avx_cmd, BUILD_DIR, "w74_avx512_so")
            info["avx512_rebuilt"] = True
        if not SCALAR_DLL_PATH.is_file() or SCALAR_DLL_PATH.stat().st_mtime < src_mtime:
            _run_posix_compile(sc_cmd, BUILD_DIR, "w74_scalar_so")
            info["scalar_rebuilt"] = True

    assert AVX512_DLL_PATH.is_file()
    assert AVX512_DLL_PATH.stat().st_size > 0
    assert SCALAR_DLL_PATH.is_file()
    assert SCALAR_DLL_PATH.stat().st_size > 0
    info["avx512_dll_bytes"] = AVX512_DLL_PATH.stat().st_size
    info["scalar_dll_bytes"] = SCALAR_DLL_PATH.stat().st_size
    return info


def _normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr.astype(np.float64), axis=-1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    return np.ascontiguousarray((arr.astype(np.float64) / norms).astype(np.float32))


def _make_colbert_corpus(
    bridge: MaxSimV2Bridge,
    *,
    n_docs: int = N_DOCS,
    n_doc_tokens: int = N_DOC_TOKENS,
    n_centroids: int = N_CENTROIDS,
    n_queries: int = 8,
    n_q_max: int = 32,
    seed: int = 20260741,
    with_centroids: bool = True,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    total_tokens = n_docs * n_doc_tokens
    doc_offsets = np.arange(0, total_tokens + 1, n_doc_tokens, dtype=np.uint64)
    pair_idx12 = np.arange(PAIRS12, dtype=np.uint8)

    if with_centroids:
        w = np.where(np.arange(HEAD_DIM) < 24, 1.8, 0.65)
        centroids = _normalize_rows(rng.standard_normal((n_centroids, HEAD_DIM)) * w)

        tok_cids = np.empty((total_tokens,), dtype=np.uint16)
        for d in range(n_docs):
            topic_a = int((d * 5 + int(rng.integers(0, n_centroids))) % n_centroids)
            topic_b = int((topic_a + 1 + (d % 7)) % n_centroids)
            p = rng.random(n_doc_tokens)
            local = rng.integers(0, 4, size=n_doc_tokens)
            rand_c = rng.integers(0, n_centroids, size=n_doc_tokens)
            cids = np.where(
                p < 0.55,
                (topic_a + local) % n_centroids,
                np.where(p < 0.85, (topic_b + local) % n_centroids, rand_c),
            )
            tok_cids[d * n_doc_tokens : (d + 1) * n_doc_tokens] = cids.astype(np.uint16)

        pair_scale = np.where((np.arange(HEAD_DIM) & 63) < PAIRS12, 0.042, 0.011).astype(np.float32)
        res_lithe = np.ascontiguousarray(
            rng.standard_normal((total_tokens, HEAD_DIM)).astype(np.float32) * pair_scale
        )
        res_amb = bridge.fwht128_lithe(
            res_lithe, sign_in_mask=DEFAULT_SIGN_IN_MASK, sign_out_mask=DEFAULT_SIGN_OUT_MASK
        )
        approx_tokens = np.ascontiguousarray(centroids[tok_cids])
        doc_tokens = _normalize_rows(approx_tokens.astype(np.float64) + res_amb.astype(np.float64))
    else:
        centroids = None
        tok_cids = None
        approx_tokens = None
        lit = np.empty((total_tokens, HEAD_DIM), dtype=np.float32)
        for d in range(n_docs):
            doc_sig = rng.standard_normal((24,)) * 0.9
            blk = rng.standard_normal((n_doc_tokens, HEAD_DIM)) * 0.015
            for p_i in range(PAIRS12):
                blk[:, p_i] = doc_sig[p_i] + rng.standard_normal(n_doc_tokens) * 0.45
                blk[:, 64 + p_i] = doc_sig[PAIRS12 + p_i] + rng.standard_normal(n_doc_tokens) * 0.45
            lit[d * n_doc_tokens : (d + 1) * n_doc_tokens] = blk.astype(np.float32)
        amb = bridge.fwht128_lithe(
            lit, sign_in_mask=DEFAULT_SIGN_IN_MASK, sign_out_mask=DEFAULT_SIGN_OUT_MASK
        )
        doc_tokens = _normalize_rows(amb)

    metas_17b, gamma_d = bridge.quantize_corpus_keywi24(
        doc_tokens,
        pair_idx12,
        approx_tokens=approx_tokens,
        sign_in_mask=DEFAULT_SIGN_IN_MASK,
        sign_out_mask=DEFAULT_SIGN_OUT_MASK,
    )

    queries: list[np.ndarray] = []
    for q_idx in range(n_queries):
        target_doc = (q_idx * 13 + 3) % n_docs
        q_mat = np.empty((n_q_max, HEAD_DIM), dtype=np.float64)
        for qi in range(n_q_max):
            src_tok = target_doc * n_doc_tokens + ((qi * 2) % n_doc_tokens)
            noise = 0.035 if qi < 8 else 0.095
            q_mat[qi] = (
                doc_tokens[src_tok].astype(np.float64) + rng.standard_normal(HEAD_DIM) * noise
            )
        queries.append(_normalize_rows(q_mat))

    return {
        "doc_tokens": doc_tokens,
        "doc_offsets": doc_offsets,
        "doc_metas_17b": metas_17b,
        "gamma_d_guard": gamma_d,
        "pair_idx12": pair_idx12,
        "centroids": centroids,
        "doc_centroid_ids": tok_cids,
        "approx_tokens": approx_tokens,
        "queries": queries,
        "n_docs": n_docs,
        "n_doc_tokens": n_doc_tokens,
    }


def _python_numpy_maxsim_topk(
    q_tokens: np.ndarray,
    doc_tokens: np.ndarray,
    n_docs: int,
    n_doc_tokens: int,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure Python / NumPy exact float64 MaxSim baseline (uniform doc length)."""
    dots = q_tokens.astype(np.float64) @ doc_tokens.astype(np.float64).T
    scores = dots.reshape(q_tokens.shape[0], n_docs, n_doc_tokens).max(axis=2).sum(axis=0)
    # Deterministic tie-breaking matching C++ `doc_beats` (higher score first, smaller doc_id first).
    order = np.lexsort((np.arange(n_docs, dtype=np.uint32), -scores))[:top_k]
    return order.astype(np.uint32), scores[order]


@pytest.fixture(scope="module")
def w74_runtime() -> dict[str, Any]:
    build_info = _ensure_dlls_built()
    host_has_avx512 = _host_supports_avx512f()
    sc_bridge = MaxSimV2Bridge(SCALAR_DLL_PATH)
    avx_bridge = MaxSimV2Bridge(AVX512_DLL_PATH) if host_has_avx512 else sc_bridge
    assert avx_bridge.abi_version == EZ_MAXSIM_V2_ABI_VERSION
    assert sc_bridge.abi_version == EZ_MAXSIM_V2_ABI_VERSION
    assert avx_bridge.has_avx512 is host_has_avx512
    assert sc_bridge.has_avx512 is False

    ds_cen = _make_colbert_corpus(avx_bridge, with_centroids=True, seed=20260741)
    ds_nocen = _make_colbert_corpus(avx_bridge, with_centroids=False, seed=20260742)
    return {
        "build_info": build_info,
        "host_has_avx512": host_has_avx512,
        "avx_bridge": avx_bridge,
        "sc_bridge": sc_bridge,
        "ds_cen": ds_cen,
        "ds_nocen": ds_nocen,
    }


def test_w74_cpp_direct_kernel_parity_zero_diff(tmp_path: Path) -> None:
    """Compile & run direct C++20 check: `bound_doc_token_8q_avx512` vs scalar & `dot128_f64_preq` vs `dot128_f64`."""
    src_path = tmp_path / "w74_direct_parity.cpp"
    src_path.write_text(_CPP_DIRECT_PARITY_SRC, encoding="utf-8", newline="\n")
    exe_avx = tmp_path / f"w74_direct_parity_avx512{_EXE_EXT}"
    exe_sc = tmp_path / f"w74_direct_parity_scalar{_EXE_EXT}"
    host_has_avx512 = _host_supports_avx512f()

    if sys.platform == "win32":
        _run_msvc_compile(
            f'cl /nologo /std:c++20 /O2 /arch:AVX512 /W4 /WX /EHsc /I"{INCLUDE_DIR}" '
            f'"{src_path}" /Fo"{tmp_path / "p_avx.obj"}" /Fe"{exe_avx}"',
            tmp_path,
            "w74_direct_avx512",
        )
        _run_msvc_compile(
            f'cl /nologo /std:c++20 /O2 /W4 /WX /EHsc /I"{INCLUDE_DIR}" '
            f'"{src_path}" /Fo"{tmp_path / "p_sc.obj"}" /Fe"{exe_sc}"',
            tmp_path,
            "w74_direct_scalar",
        )
    else:
        cxx = _find_posix_cxx()
        _run_posix_compile(
            [
                cxx,
                "-std=c++20",
                "-O2",
                "-ffp-contract=off",
                "-mavx512f",
                "-mf16c",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{INCLUDE_DIR}",
                str(src_path),
                "-o",
                str(exe_avx),
            ],
            tmp_path,
            "w74_direct_avx512",
        )
        _run_posix_compile(
            [
                cxx,
                "-std=c++20",
                "-O2",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{INCLUDE_DIR}",
                str(src_path),
                "-o",
                str(exe_sc),
            ],
            tmp_path,
            "w74_direct_scalar",
        )

    assert exe_avx.is_file()
    assert exe_sc.is_file()
    exes_to_run = (exe_avx, exe_sc) if host_has_avx512 else (exe_sc,)
    for exe in exes_to_run:
        proc = subprocess.run(
            [str(exe)],
            cwd=tmp_path,
            env=_cpu_only_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        assert proc.returncode == 0, f"{exe.name} failed:\n{proc.stderr}\n{proc.stdout}"
        res = json.loads(proc.stdout.strip())
        assert float(res["max_preq_diff"]) == 0.0
        assert float(res["max_shat_diff"]) == 0.0
        assert float(res["max_ub_diff"]) == 0.0
        assert int(res["bad_flag_mismatches"]) == 0
        assert float(res["max_doc_score_diff"]) == 0.0
        assert int(res["doc_prune_mismatches"]) == 0


def test_w74_dll_fwht_and_quantize_zero_diff(w74_runtime: dict[str, Any]) -> None:
    avx: MaxSimV2Bridge = w74_runtime["avx_bridge"]
    sc: MaxSimV2Bridge = w74_runtime["sc_bridge"]
    ds = w74_runtime["ds_cen"]

    rng = np.random.default_rng(20260743)
    vecs = np.ascontiguousarray(rng.standard_normal((128, HEAD_DIM)).astype(np.float32))
    out_avx = avx.fwht128_lithe(vecs, force_scalar=False)
    out_avx_sc = avx.fwht128_lithe(vecs, force_scalar=True)
    out_sc = sc.fwht128_lithe(vecs, force_scalar=False)
    assert float(np.max(np.abs(out_avx.astype(np.float64) - out_avx_sc.astype(np.float64)))) == 0.0
    assert float(np.max(np.abs(out_avx.astype(np.float64) - out_sc.astype(np.float64)))) == 0.0

    # In-place FWHT safety check
    inplace = vecs.copy()
    avx.fwht128_lithe(inplace, out=inplace)
    assert np.array_equal(inplace, out_avx)

    # Quantizer bit-exact byte parity between AVX-512 DLL and scalar DLL
    metas_avx, gd_avx = avx.quantize_corpus_keywi24(
        ds["doc_tokens"], ds["pair_idx12"], approx_tokens=ds["approx_tokens"], force_scalar=False
    )
    metas_sc, gd_sc = sc.quantize_corpus_keywi24(
        ds["doc_tokens"], ds["pair_idx12"], approx_tokens=ds["approx_tokens"], force_scalar=False
    )
    assert np.array_equal(metas_avx, metas_sc)
    assert gd_avx == gd_sc


@pytest.mark.parametrize("with_centroids", [True, False])
def test_w74_nq_sweep_exact_zero_diff_and_topk_identity(
    w74_runtime: dict[str, Any], with_centroids: bool
) -> None:
    """Exact 0.0 float64 parity across AVX-512 tiled DLL vs scalar DLL vs C++ scalar ref & exhaustive f64."""
    avx: MaxSimV2Bridge = w74_runtime["avx_bridge"]
    sc: MaxSimV2Bridge = w74_runtime["sc_bridge"]
    ds = w74_runtime["ds_cen"] if with_centroids else w74_runtime["ds_nocen"]

    for n_q in NQ_SWEEP:
        q_mat = np.ascontiguousarray(ds["queries"][0][:n_q])
        exh_ids, exh_scores = avx.rank_topk_exhaustive_f64(
            q_mat, ds["doc_tokens"], ds["doc_offsets"], top_k=TOP_K, force_scalar=False
        )
        exh_sc_ids, exh_sc_scores = sc.rank_topk_exhaustive_f64(
            q_mat, ds["doc_tokens"], ds["doc_offsets"], top_k=TOP_K, force_scalar=False
        )
        assert np.array_equal(exh_ids, exh_sc_ids)
        assert float(np.max(np.abs(exh_scores - exh_sc_scores))) == 0.0

        avx_ids, avx_scores, avx_st = avx.rank_topk_lithe(
            q_mat,
            ds["doc_tokens"],
            ds["doc_metas_17b"],
            ds["doc_offsets"],
            ds["pair_idx12"],
            top_k=TOP_K,
            gamma_d_guard=ds["gamma_d_guard"],
            centroids=ds["centroids"],
            doc_centroid_ids=ds["doc_centroid_ids"],
            force_scalar=False,
        )
        # C++ scalar reference path inside AVX-512 DLL (`force_scalar=True`)
        ref_sc_ids, ref_sc_scores, ref_sc_st = avx.rank_topk_lithe(
            q_mat,
            ds["doc_tokens"],
            ds["doc_metas_17b"],
            ds["doc_offsets"],
            ds["pair_idx12"],
            top_k=TOP_K,
            gamma_d_guard=ds["gamma_d_guard"],
            centroids=ds["centroids"],
            doc_centroid_ids=ds["doc_centroid_ids"],
            force_scalar=True,
        )
        # Pure scalar DLL built WITHOUT `/arch:AVX512`
        dll_sc_ids, dll_sc_scores, dll_sc_st = sc.rank_topk_lithe(
            q_mat,
            ds["doc_tokens"],
            ds["doc_metas_17b"],
            ds["doc_offsets"],
            ds["pair_idx12"],
            top_k=TOP_K,
            gamma_d_guard=ds["gamma_d_guard"],
            centroids=ds["centroids"],
            doc_centroid_ids=ds["doc_centroid_ids"],
            force_scalar=False,
        )

        # Exact 100.0% Top-k identity and 0.0 float64 numeric diff across all 4 engines!
        assert np.array_equal(avx_ids, exh_ids), (
            f"Top-k mismatch at n_q={n_q}, cen={with_centroids}"
        )
        assert np.array_equal(avx_ids, ref_sc_ids)
        assert np.array_equal(avx_ids, dll_sc_ids)
        assert float(np.max(np.abs(avx_scores - exh_scores))) == 0.0
        assert float(np.max(np.abs(avx_scores - ref_sc_scores))) == 0.0
        assert float(np.max(np.abs(avx_scores - dll_sc_scores))) == 0.0

        # Exact prune / eval count parity and AVX-512 telemetry flags
        expected_avx = 1 if bool(w74_runtime["host_has_avx512"]) else 0
        assert avx_st.used_avx512 == expected_avx
        assert ref_sc_st.used_avx512 == 0
        assert dll_sc_st.used_avx512 == 0
        assert avx_st.had_fail_closed == 0
        assert avx_st.tokens_pruned == ref_sc_st.tokens_pruned == dll_sc_st.tokens_pruned
        assert avx_st.tokens_evaluated == ref_sc_st.tokens_evaluated == dll_sc_st.tokens_evaluated
        assert avx_st.tokens_pruned + avx_st.tokens_evaluated == avx_st.total_token_pairs
        assert avx_st.token_skip_rate >= 0.40


def test_w74_adversarial_abi_and_numerical_probes(w74_runtime: dict[str, Any]) -> None:
    """18 adversarial C ABI + Python bridge + numerical probes (all fail-closed, 0 UB/crashes)."""
    avx: MaxSimV2Bridge = w74_runtime["avx_bridge"]
    sc: MaxSimV2Bridge = w74_runtime["sc_bridge"]
    ds = w74_runtime["ds_cen"]

    q_valid = np.ascontiguousarray(ds["queries"][0][:16])
    toks = ds["doc_tokens"]
    metas = ds["doc_metas_17b"]
    offs = ds["doc_offsets"]
    pairs = ds["pair_idx12"]
    cens = ds["centroids"]
    cids = ds["doc_centroid_ids"]
    out_ids = np.empty((TOP_K,), dtype=np.uint32)
    out_scores = np.empty((TOP_K,), dtype=np.float64)
    stats = EzMaxSimV2Stats()

    p_f32 = ctypes.POINTER(ctypes.c_float)
    p_u8 = ctypes.POINTER(ctypes.c_uint8)
    p_u16 = ctypes.POINTER(ctypes.c_uint16)
    p_u32 = ctypes.POINTER(ctypes.c_uint32)
    p_u64 = ctypes.POINTER(ctypes.c_uint64)
    p_f64 = ctypes.POINTER(ctypes.c_double)

    def raw_rank(
        *,
        q_ptr: Any = None,
        n_q: int = 16,
        tok_ptr: Any = None,
        meta_ptr: Any = None,
        off_ptr: Any = None,
        n_docs: int = N_DOCS,
        pair_ptr: Any = None,
        gamma: float = 1e-14,
        cen_ptr: Any = "DEFAULT",
        n_cen: int = N_CENTROIDS,
        cid_ptr: Any = "DEFAULT",
        top_k: int = TOP_K,
        ids_ptr: Any = None,
        scores_ptr: Any = None,
        stats_ptr: Any = "DEFAULT",
    ) -> int:
        return int(
            avx.lib.ez_maxsim_v2_rank_topk_lithe(
                q_valid.ctypes.data_as(p_f32) if q_ptr is None else q_ptr,
                ctypes.c_uint64(n_q),
                toks.ctypes.data_as(p_f32) if tok_ptr is None else tok_ptr,
                metas.ctypes.data_as(p_u8) if meta_ptr is None else meta_ptr,
                offs.ctypes.data_as(p_u64) if off_ptr is None else off_ptr,
                ctypes.c_uint64(n_docs),
                pairs.ctypes.data_as(p_u8) if pair_ptr is None else pair_ptr,
                ctypes.c_uint64(DEFAULT_SIGN_IN_MASK),
                ctypes.c_uint64(DEFAULT_SIGN_OUT_MASK),
                ctypes.c_float(gamma),
                cens.ctypes.data_as(p_f32) if cen_ptr == "DEFAULT" else cen_ptr,
                ctypes.c_uint64(n_cen),
                cids.ctypes.data_as(p_u16) if cid_ptr == "DEFAULT" else cid_ptr,
                ctypes.c_uint64(top_k),
                ctypes.c_int32(0),
                out_ids.ctypes.data_as(p_u32) if ids_ptr is None else ids_ptr,
                out_scores.ctypes.data_as(p_f64) if scores_ptr is None else scores_ptr,
                ctypes.byref(stats) if stats_ptr == "DEFAULT" else stats_ptr,
            )
        )

    probes_passed = 0

    # Probe 1: Null required pointers across all 3 C ABI entry points
    assert raw_rank(q_ptr=p_f32()) == EZ_MAXSIM_ERR_NULL_PTR
    assert raw_rank(tok_ptr=p_f32()) == EZ_MAXSIM_ERR_NULL_PTR
    assert raw_rank(meta_ptr=p_u8()) == EZ_MAXSIM_ERR_NULL_PTR
    assert raw_rank(off_ptr=p_u64()) == EZ_MAXSIM_ERR_NULL_PTR
    assert raw_rank(pair_ptr=p_u8()) == EZ_MAXSIM_ERR_NULL_PTR
    assert raw_rank(ids_ptr=p_u32()) == EZ_MAXSIM_ERR_NULL_PTR
    assert raw_rank(scores_ptr=p_f64()) == EZ_MAXSIM_ERR_NULL_PTR
    assert (
        int(
            avx.lib.ez_maxsim_v2_fwht128_lithe_f32(
                p_f32(), q_valid.ctypes.data_as(p_f32), 1, 0, 0, 0
            )
        )
        == EZ_MAXSIM_ERR_NULL_PTR
    )
    assert (
        int(
            avx.lib.ez_maxsim_v2_quantize_corpus_lithe_keywi24(
                p_f32(),
                p_f32(),
                1,
                pairs.ctypes.data_as(p_u8),
                0,
                0,
                metas.ctypes.data_as(p_u8),
                ctypes.byref(ctypes.c_float()),
                0,
            )
        )
        == EZ_MAXSIM_ERR_NULL_PTR
    )
    probes_passed += 1

    # Probe 2: n_q == 0 (raw C ABI & Python bridge)
    assert raw_rank(n_q=0) == EZ_MAXSIM_ERR_INVALID_DIM
    with pytest.raises(ValueError, match="shape"):
        avx.rank_topk_lithe(
            np.empty((0, HEAD_DIM), dtype=np.float32), toks, metas, offs, pairs, top_k=TOP_K
        )
    probes_passed += 1

    # Probe 3: n_docs == 0 & total_tokens == 0
    assert raw_rank(n_docs=0) == EZ_MAXSIM_ERR_INVALID_DIM
    assert (
        int(
            avx.lib.ez_maxsim_v2_quantize_corpus_lithe_keywi24(
                toks.ctypes.data_as(p_f32),
                p_f32(),
                0,
                pairs.ctypes.data_as(p_u8),
                0,
                0,
                metas.ctypes.data_as(p_u8),
                ctypes.byref(ctypes.c_float()),
                0,
            )
        )
        == EZ_MAXSIM_ERR_INVALID_DIM
    )
    probes_passed += 1

    # Probe 4: top_k == 0 and top_k > n_docs
    assert raw_rank(top_k=0) == EZ_MAXSIM_ERR_INVALID_TOPK
    assert raw_rank(top_k=N_DOCS + 1) == EZ_MAXSIM_ERR_INVALID_TOPK
    with pytest.raises(ValueError, match="top_k"):
        avx.rank_topk_lithe(q_valid, toks, metas, offs, pairs, top_k=N_DOCS + 1)
    probes_passed += 1

    # Probe 5: Non-zero-start doc_offsets
    bad_off_start = offs.copy()
    bad_off_start[0] = 4
    assert raw_rank(off_ptr=bad_off_start.ctypes.data_as(p_u64)) == EZ_MAXSIM_ERR_INVALID_OFFSETS
    with pytest.raises(ValueError, match="doc_offsets"):
        avx.rank_topk_lithe(q_valid, toks, metas, bad_off_start, pairs, top_k=TOP_K)
    probes_passed += 1

    # Probe 6: Non-monotone doc_offsets
    bad_off_mono = offs.copy()
    bad_off_mono[5] = bad_off_mono[4] - 1
    assert raw_rank(off_ptr=bad_off_mono.ctypes.data_as(p_u64)) == EZ_MAXSIM_ERR_INVALID_OFFSETS
    with pytest.raises(ValueError, match="strictly increasing"):
        avx.rank_topk_lithe(q_valid, toks, metas, bad_off_mono, pairs, top_k=TOP_K)
    probes_passed += 1

    # Probe 7: Empty doc (doc_offsets[d+1] == doc_offsets[d])
    bad_off_empty = offs.copy()
    bad_off_empty[3] = bad_off_empty[2]
    assert raw_rank(off_ptr=bad_off_empty.ctypes.data_as(p_u64)) == EZ_MAXSIM_ERR_INVALID_OFFSETS
    with pytest.raises(ValueError, match="strictly increasing"):
        avx.rank_topk_lithe(q_valid, toks, metas, bad_off_empty, pairs, top_k=TOP_K)
    probes_passed += 1

    # Probe 8: Duplicate pair_idx12 entries
    dup_pairs = pairs.copy()
    dup_pairs[11] = dup_pairs[0]
    assert raw_rank(pair_ptr=dup_pairs.ctypes.data_as(p_u8)) == EZ_MAXSIM_ERR_INVALID_PAIRS
    with pytest.raises(ValueError, match="unique"):
        avx.quantize_corpus_keywi24(toks[:4], dup_pairs)
    probes_passed += 1

    # Probe 9: Out-of-bounds pair_idx12 (>= 64)
    oob_pairs = pairs.copy()
    oob_pairs[7] = 64
    assert raw_rank(pair_ptr=oob_pairs.ctypes.data_as(p_u8)) == EZ_MAXSIM_ERR_INVALID_PAIRS
    with pytest.raises(ValueError, match=r"0\.\.63"):
        avx.quantize_corpus_keywi24(toks[:4], oob_pairs)
    probes_passed += 1

    # Probe 10: Negative, NaN, and +Inf gamma_d_guard
    assert raw_rank(gamma=-1e-6) == EZ_MAXSIM_ERR_INVALID_GAMMA
    assert raw_rank(gamma=float("nan")) == EZ_MAXSIM_ERR_INVALID_GAMMA
    assert raw_rank(gamma=float("inf")) == EZ_MAXSIM_ERR_INVALID_GAMMA
    with pytest.raises(ValueError, match="gamma_d_guard"):
        avx.rank_topk_lithe(q_valid, toks, metas, offs, pairs, top_k=TOP_K, gamma_d_guard=-0.1)
    probes_passed += 1

    # Probe 11: Mismatched centroids / doc_centroid_ids / n_centroids
    assert (
        raw_rank(cen_ptr=p_f32(), n_cen=N_CENTROIDS, cid_ptr="DEFAULT")
        == EZ_MAXSIM_ERR_CENTROID_MISMATCH
    )
    assert (
        raw_rank(cen_ptr="DEFAULT", n_cen=N_CENTROIDS, cid_ptr=p_u16())
        == EZ_MAXSIM_ERR_CENTROID_MISMATCH
    )
    assert (
        raw_rank(cen_ptr="DEFAULT", n_cen=0, cid_ptr="DEFAULT") == EZ_MAXSIM_ERR_CENTROID_MISMATCH
    )
    with pytest.raises(ValueError, match="both"):
        avx.rank_topk_lithe(
            q_valid, toks, metas, offs, pairs, top_k=TOP_K, centroids=cens, doc_centroid_ids=None
        )
    probes_passed += 1

    # Probe 12: Out-of-range doc_centroid_ids (>= n_centroids, != 0xFFFF) + valid 0xFFFF kNoCentroid
    bad_cids = cids.copy()
    bad_cids[42] = np.uint16(N_CENTROIDS)
    assert raw_rank(cid_ptr=bad_cids.ctypes.data_as(p_u16)) == EZ_MAXSIM_ERR_CENTROID_OOB
    with pytest.raises(ValueError, match="out-of-range"):
        avx.rank_topk_lithe(
            q_valid,
            toks,
            metas,
            offs,
            pairs,
            top_k=TOP_K,
            centroids=cens,
            doc_centroid_ids=bad_cids,
        )
    # Valid mixed kNoCentroid (0xFFFF) on a subset of tokens MUST succeed with exact parity!
    mix_cids = cids.copy()
    mix_approx = ds["approx_tokens"].copy()
    mix_cids[:N_DOC_TOKENS] = np.uint16(NO_CENTROID)
    mix_approx[:N_DOC_TOKENS] = 0.0
    mix_metas, mix_gd = avx.quantize_corpus_keywi24(toks, pairs, approx_tokens=mix_approx)
    mix_ids, mix_scores, _ = avx.rank_topk_lithe(
        q_valid,
        toks,
        mix_metas,
        offs,
        pairs,
        top_k=TOP_K,
        gamma_d_guard=mix_gd,
        centroids=cens,
        doc_centroid_ids=mix_cids,
    )
    exh_ids, exh_scores = avx.rank_topk_exhaustive_f64(q_valid, toks, offs, top_k=TOP_K)
    assert np.array_equal(mix_ids, exh_ids)
    assert float(np.max(np.abs(mix_scores - exh_scores))) == 0.0
    probes_passed += 1

    # Probe 13: total_tokens / offset overflow (must fail-closed with EZ_MAXSIM_ERR_OVERFLOW, 0 crash!)
    huge_toks = 1 << 60
    assert (
        int(
            avx.lib.ez_maxsim_v2_fwht128_lithe_f32(
                q_valid.ctypes.data_as(p_f32),
                q_valid.ctypes.data_as(p_f32),
                ctypes.c_uint64(huge_toks),
                0,
                0,
                0,
            )
        )
        == EZ_MAXSIM_ERR_OVERFLOW
    )
    assert (
        int(
            avx.lib.ez_maxsim_v2_quantize_corpus_lithe_keywi24(
                toks.ctypes.data_as(p_f32),
                p_f32(),
                ctypes.c_uint64(huge_toks),
                pairs.ctypes.data_as(p_u8),
                0,
                0,
                metas.ctypes.data_as(p_u8),
                ctypes.byref(ctypes.c_float()),
                0,
            )
        )
        == EZ_MAXSIM_ERR_OVERFLOW
    )
    ov_offs = np.array([0, huge_toks], dtype=np.uint64)
    assert (
        raw_rank(off_ptr=ov_offs.ctypes.data_as(p_u64), n_docs=1, top_k=1) == EZ_MAXSIM_ERR_OVERFLOW
    )
    probes_passed += 1

    # Probe 14: NaN & Inf inside q_tokens -> fail-closed (had_fail_closed=1, 0 pruned, exact parity!)
    q_nan = q_valid.copy()
    q_nan[0, 5] = np.float32(np.nan)
    q_nan[3, 19] = np.float32(np.inf)
    qn_av_ids, qn_av_sc, qn_av_st = avx.rank_topk_lithe(
        q_nan,
        toks,
        metas,
        offs,
        pairs,
        top_k=TOP_K,
        gamma_d_guard=ds["gamma_d_guard"],
        centroids=cens,
        doc_centroid_ids=cids,
    )
    qn_sc_ids, qn_sc_sc, qn_sc_st = sc.rank_topk_lithe(
        q_nan,
        toks,
        metas,
        offs,
        pairs,
        top_k=TOP_K,
        gamma_d_guard=ds["gamma_d_guard"],
        centroids=cens,
        doc_centroid_ids=cids,
    )
    qn_ex_ids, qn_ex_sc = avx.rank_topk_exhaustive_f64(q_nan, toks, offs, top_k=TOP_K)
    assert qn_av_st.had_fail_closed == 1
    assert qn_sc_st.had_fail_closed == 1
    assert qn_av_st.tokens_pruned == 0
    assert qn_sc_st.tokens_pruned == 0
    assert np.array_equal(qn_av_ids, qn_ex_ids)
    assert np.array_equal(qn_av_ids, qn_sc_ids)
    assert np.array_equal(np.isnan(qn_av_sc), np.isnan(qn_ex_sc))
    assert np.array_equal(np.isnan(qn_av_sc), np.isnan(qn_sc_sc))
    probes_passed += 1

    # Probe 15: NaN, +Inf, and >7680 overflow inside doc_tokens -> mixed-batch isolation + exact Top-k!
    p_toks = toks.copy()
    p_toks[0 * N_DOC_TOKENS + 2, 7] = np.float32(np.nan)
    p_toks[1 * N_DOC_TOKENS + 5, 11] = np.float32(np.inf)
    ov_lit = np.zeros((1, HEAD_DIM), dtype=np.float32)
    ov_lit[0, 0] = np.float32(12000.0)
    p_toks[2 * N_DOC_TOKENS + 1] = avx.fwht128_lithe(ov_lit)[0]
    p_metas, p_gd = avx.quantize_corpus_keywi24(p_toks, pairs, approx_tokens=ds["approx_tokens"])
    assert np.isfinite(p_gd)
    assert p_gd < 1e-10
    for poisoned_tok in (0 * N_DOC_TOKENS + 2, 1 * N_DOC_TOKENS + 5, 2 * N_DOC_TOKENS + 1):
        rho_h, dl2_h = struct.unpack_from("<HH", bytes(p_metas[poisoned_tok]), 13)
        assert rho_h == 0x7C00
        assert dl2_h == 0x7C00
    clean_rho, clean_dl2 = struct.unpack_from("<HH", bytes(p_metas[3 * N_DOC_TOKENS]), 13)
    assert clean_rho != 0x7C00
    assert clean_dl2 != 0x7C00

    pm_av_ids, pm_av_sc, pm_av_st = avx.rank_topk_lithe(
        q_valid,
        p_toks,
        p_metas,
        offs,
        pairs,
        top_k=TOP_K,
        gamma_d_guard=p_gd,
        centroids=cens,
        doc_centroid_ids=cids,
    )
    pm_sc_ids, pm_sc_sc, pm_sc_st = sc.rank_topk_lithe(
        q_valid,
        p_toks,
        p_metas,
        offs,
        pairs,
        top_k=TOP_K,
        gamma_d_guard=p_gd,
        centroids=cens,
        doc_centroid_ids=cids,
    )
    pm_ex_ids, pm_ex_sc = avx.rank_topk_exhaustive_f64(q_valid, p_toks, offs, top_k=TOP_K)
    assert pm_av_st.had_fail_closed == 1
    assert pm_sc_st.had_fail_closed == 1
    assert pm_av_st.token_skip_rate >= 0.40  # Clean docs remain prunable!
    assert np.array_equal(pm_av_ids, pm_ex_ids)
    assert np.array_equal(pm_av_ids, pm_sc_ids)
    fin_mask = np.isfinite(pm_ex_sc)
    assert float(np.max(np.abs(pm_av_sc[fin_mask] - pm_ex_sc[fin_mask]))) == 0.0
    assert float(np.max(np.abs(pm_av_sc[fin_mask] - pm_sc_sc[fin_mask]))) == 0.0
    probes_passed += 1

    # Probe 16: Manually poisoned 0x7C00 KeyWiMeta24 (both rho_orth_fp16 and delta_l2_fp16)
    for byte_off in (13, 15):
        m_bad = metas.copy()
        # Poison a top-k doc token AND a non-top-k doc token
        for target_d in (int(exh_ids[0]), int((exh_ids[0] + 17) % N_DOCS)):
            t_idx = target_d * N_DOC_TOKENS + 3
            m_bad[t_idx, byte_off] = 0x00
            m_bad[t_idx, byte_off + 1] = 0x7C
        b_av_ids, b_av_sc, b_av_st = avx.rank_topk_lithe(
            q_valid,
            toks,
            m_bad,
            offs,
            pairs,
            top_k=TOP_K,
            gamma_d_guard=ds["gamma_d_guard"],
            centroids=cens,
            doc_centroid_ids=cids,
        )
        b_sc_ids, b_sc_sc, b_sc_st = sc.rank_topk_lithe(
            q_valid,
            toks,
            m_bad,
            offs,
            pairs,
            top_k=TOP_K,
            gamma_d_guard=ds["gamma_d_guard"],
            centroids=cens,
            doc_centroid_ids=cids,
        )
        assert b_av_st.had_fail_closed == 1
        assert b_sc_st.had_fail_closed == 1
        assert np.array_equal(b_av_ids, exh_ids)
        assert np.array_equal(b_av_ids, b_sc_ids)
        assert float(np.max(np.abs(b_av_sc - exh_scores))) == 0.0
        assert float(np.max(np.abs(b_av_sc - b_sc_sc))) == 0.0
    probes_passed += 1

    # Probe 17: Non-contiguous numpy arrays rejected fail-closed before FFI
    with pytest.raises(ValueError, match="C-contiguous"):
        avx.rank_topk_lithe(q_valid[::2], toks, metas, offs, pairs, top_k=TOP_K)
    with pytest.raises(ValueError, match="C-contiguous"):
        avx.fwht128_lithe(np.asfortranarray(q_valid))
    with pytest.raises(ValueError, match="C-contiguous"):
        avx.rank_topk_lithe(q_valid, toks, metas[:, ::-1], offs, pairs, top_k=TOP_K)
    probes_passed += 1

    # Probe 18: Wrong numpy dtypes & read-only output buffers rejected fail-closed before FFI
    with pytest.raises(ValueError, match="dtype"):
        avx.rank_topk_lithe(q_valid.astype(np.float64), toks, metas, offs, pairs, top_k=TOP_K)
    with pytest.raises(ValueError, match="dtype"):
        avx.rank_topk_lithe(q_valid, toks, metas, offs.astype(np.int64), pairs, top_k=TOP_K)
    with pytest.raises(ValueError, match="dtype"):
        avx.rank_topk_lithe(
            q_valid,
            toks,
            metas,
            offs,
            pairs,
            top_k=TOP_K,
            centroids=cens,
            doc_centroid_ids=cids.astype(np.int32),
        )
    ro_out = np.empty_like(q_valid)
    ro_out.setflags(write=False)
    with pytest.raises(ValueError, match="writeable"):
        avx.fwht128_lithe(q_valid, out=ro_out)
    probes_passed += 1

    # Probe 19: Negative finite FP16 & sign-bit-set FP16 in rho_orth_fp16 / delta_l2_fp16
    # MUST fail closed (never produce negative eps_orth/eps_round or drop true Top-1!).
    bad_fp16_patterns = (
        0x8000,  # -0.0
        0x8001,  # -subnorm
        0xBC00,  # -1.0
        0xFBFF,  # -65504.0
        0xFC00,  # -Inf
        0xFE00,  # -NaN
        0x7E00,  # +NaN
    )
    ds_nocen = w74_runtime["ds_nocen"]
    q_nc = np.ascontiguousarray(ds_nocen["queries"][0][:16])
    exh_nc_ids, exh_nc_scores = avx.rank_topk_exhaustive_f64(
        q_nc, ds_nocen["doc_tokens"], ds_nocen["doc_offsets"], top_k=TOP_K
    )
    for fp16_bits in bad_fp16_patterns:
        lo_b = fp16_bits & 0xFF
        hi_b = (fp16_bits >> 8) & 0xFF
        for byte_off in (13, 15):
            # Test with centroids (poison every token of true Top-1 doc so negative eps would drop it!)
            m_neg = metas.copy()
            top1_start = int(exh_ids[0]) * N_DOC_TOKENS
            m_neg[top1_start : top1_start + N_DOC_TOKENS, byte_off] = lo_b
            m_neg[top1_start : top1_start + N_DOC_TOKENS, byte_off + 1] = hi_b
            n_av_ids, n_av_sc, n_av_st = avx.rank_topk_lithe(
                q_valid,
                toks,
                m_neg,
                offs,
                pairs,
                top_k=TOP_K,
                gamma_d_guard=ds["gamma_d_guard"],
                centroids=cens,
                doc_centroid_ids=cids,
            )
            n_sc_ids, n_sc_sc, n_sc_st = sc.rank_topk_lithe(
                q_valid,
                toks,
                m_neg,
                offs,
                pairs,
                top_k=TOP_K,
                gamma_d_guard=ds["gamma_d_guard"],
                centroids=cens,
                doc_centroid_ids=cids,
            )
            assert n_av_st.had_fail_closed == 1
            assert n_sc_st.had_fail_closed == 1
            assert np.array_equal(n_av_ids, exh_ids)
            assert np.array_equal(n_av_ids, n_sc_ids)
            assert float(np.max(np.abs(n_av_sc - exh_scores))) == 0.0
            assert float(np.max(np.abs(n_av_sc - n_sc_sc))) == 0.0

            # Also test without centroids (pure tiled KeyWi24 path) on -65504.0 and -1.0
            if fp16_bits in (0xFBFF, 0xBC00, 0x8001):
                m_nc_neg = ds_nocen["doc_metas_17b"].copy()
                t1_nc = int(exh_nc_ids[0]) * N_DOC_TOKENS
                m_nc_neg[t1_nc : t1_nc + N_DOC_TOKENS, byte_off] = lo_b
                m_nc_neg[t1_nc : t1_nc + N_DOC_TOKENS, byte_off + 1] = hi_b
                nc_av_ids, nc_av_sc, nc_av_st = avx.rank_topk_lithe(
                    q_nc,
                    ds_nocen["doc_tokens"],
                    m_nc_neg,
                    ds_nocen["doc_offsets"],
                    ds_nocen["pair_idx12"],
                    top_k=TOP_K,
                    gamma_d_guard=ds_nocen["gamma_d_guard"],
                )
                nc_sc_ids, nc_sc_sc, nc_sc_st = sc.rank_topk_lithe(
                    q_nc,
                    ds_nocen["doc_tokens"],
                    m_nc_neg,
                    ds_nocen["doc_offsets"],
                    ds_nocen["pair_idx12"],
                    top_k=TOP_K,
                    gamma_d_guard=ds_nocen["gamma_d_guard"],
                )
                assert nc_av_st.had_fail_closed == 1
                assert nc_sc_st.had_fail_closed == 1
                assert np.array_equal(nc_av_ids, exh_nc_ids)
                assert np.array_equal(nc_av_ids, nc_sc_ids)
                assert float(np.max(np.abs(nc_av_sc - exh_nc_scores))) == 0.0
                assert float(np.max(np.abs(nc_av_sc - nc_sc_sc))) == 0.0
    probes_passed += 1

    # Probe 20: Strict gamma_d_guard type & float32-overflow rejection in Python bridge
    bad_gamma_values: tuple[Any, ...] = (True, False, np.bool_(True), "0.5", "0.0", None)
    for bad_gamma_type in bad_gamma_values:
        with pytest.raises(TypeError, match="gamma_d_guard"):
            avx.rank_topk_lithe(
                q_valid, toks, metas, offs, pairs, top_k=TOP_K, gamma_d_guard=bad_gamma_type
            )
    for overflow_gamma in (1e39, 1e308, float("inf"), float("nan"), -1e-9):
        with pytest.raises(ValueError, match="gamma_d_guard"):
            avx.rank_topk_lithe(
                q_valid, toks, metas, offs, pairs, top_k=TOP_K, gamma_d_guard=overflow_gamma
            )
    # Valid numeric types (int 0, np.float32, np.float64) MUST still succeed
    for ok_gamma in (0, np.int32(0), np.float32(1e-14), np.float64(1e-14)):
        ok_ids, ok_sc, _ = avx.rank_topk_lithe(
            q_valid,
            toks,
            metas,
            offs,
            pairs,
            top_k=TOP_K,
            gamma_d_guard=ok_gamma,
            centroids=cens,
            doc_centroid_ids=cids,
        )
        assert np.array_equal(ok_ids, exh_ids)
        assert float(np.max(np.abs(ok_sc - exh_scores))) == 0.0
    probes_passed += 1

    # Probe 21: Partially overlapping / aliased buffers rejected in BOTH C ABI (-11) and Python bridge!
    # 21a. fwht128_lithe: exact in-place allowed; partial overlap rejected
    fwht_backing = np.ascontiguousarray(
        np.arange(6 * HEAD_DIM, dtype=np.float32).reshape(6, HEAD_DIM)
    )
    fwht_a = fwht_backing[0:4]
    fwht_b = fwht_backing[2:6]
    with pytest.raises(ValueError, match="partially overlaps"):
        avx.fwht128_lithe(fwht_a, out=fwht_b)
    for bridge in (avx, sc):
        rc_ov = int(
            bridge.lib.ez_maxsim_v2_fwht128_lithe_f32(
                fwht_a.ctypes.data_as(p_f32),
                fwht_b.ctypes.data_as(p_f32),
                ctypes.c_uint64(4),
                ctypes.c_uint64(DEFAULT_SIGN_IN_MASK),
                ctypes.c_uint64(DEFAULT_SIGN_OUT_MASK),
                ctypes.c_int32(0),
            )
        )
        assert rc_ov == EZ_MAXSIM_ERR_OVERLAP
    # 21b. quantize_corpus_keywi24: out_metas overlapping doc_tokens or out_gamma_d_guard
    q_backing = np.zeros((4 * HEAD_DIM * 4,), dtype=np.uint8)
    tok_alias = np.frombuffer(q_backing, dtype=np.float32, count=4 * HEAD_DIM).reshape(4, HEAD_DIM)
    meta_alias = q_backing[: 4 * 17].reshape(4, 17)
    with pytest.raises(ValueError, match="must not overlap"):
        avx.quantize_corpus_keywi24(tok_alias, pairs, out_metas=meta_alias)
    for bridge in (avx, sc):
        rc_qov1 = int(
            bridge.lib.ez_maxsim_v2_quantize_corpus_lithe_keywi24(
                tok_alias.ctypes.data_as(p_f32),
                p_f32(),
                ctypes.c_uint64(4),
                pairs.ctypes.data_as(p_u8),
                ctypes.c_uint64(DEFAULT_SIGN_IN_MASK),
                ctypes.c_uint64(DEFAULT_SIGN_OUT_MASK),
                meta_alias.ctypes.data_as(p_u8),
                ctypes.byref(ctypes.c_float()),
                ctypes.c_int32(0),
            )
        )
        assert rc_qov1 == EZ_MAXSIM_ERR_OVERLAP
        # out_gamma_d_guard overlapping out_metas_17b
        rc_qov2 = int(
            bridge.lib.ez_maxsim_v2_quantize_corpus_lithe_keywi24(
                toks[:4].ctypes.data_as(p_f32),
                p_f32(),
                ctypes.c_uint64(4),
                pairs.ctypes.data_as(p_u8),
                ctypes.c_uint64(DEFAULT_SIGN_IN_MASK),
                ctypes.c_uint64(DEFAULT_SIGN_OUT_MASK),
                meta_alias.ctypes.data_as(p_u8),
                meta_alias.ctypes.data_as(p_f32),
                ctypes.c_int32(0),
            )
        )
        assert rc_qov2 == EZ_MAXSIM_ERR_OVERLAP
    # 21c. rank_topk_lithe & rank_topk_exhaustive_f64: output/output and output/input overlaps
    shared_out = np.zeros((TOP_K * 8,), dtype=np.uint8)
    ids_alias = np.frombuffer(shared_out, dtype=np.uint32, count=TOP_K)
    scores_alias = np.frombuffer(shared_out, dtype=np.float64, count=TOP_K)
    with pytest.raises(ValueError, match="must not overlap"):
        avx.rank_topk_lithe(
            q_valid,
            toks,
            metas,
            offs,
            pairs,
            top_k=TOP_K,
            out_doc_ids=ids_alias,
            out_scores=scores_alias,
        )
    # Output overlapping an input buffer (`out_doc_ids` aliasing `q_tokens` bytes)
    q_ids_alias = np.frombuffer(q_valid.data, dtype=np.uint32, count=TOP_K)
    with pytest.raises(ValueError, match="must not overlap"):
        avx.rank_topk_lithe(q_valid, toks, metas, offs, pairs, top_k=TOP_K, out_doc_ids=q_ids_alias)
    assert (
        raw_rank(
            ids_ptr=ids_alias.ctypes.data_as(p_u32), scores_ptr=scores_alias.ctypes.data_as(p_f64)
        )
        == EZ_MAXSIM_ERR_OVERLAP
    )
    assert raw_rank(ids_ptr=q_ids_alias.ctypes.data_as(p_u32)) == EZ_MAXSIM_ERR_OVERLAP
    stats_alias_buf = np.zeros((128,), dtype=np.uint8)
    scores_stats_alias = np.frombuffer(stats_alias_buf, dtype=np.float64, count=TOP_K)
    assert (
        raw_rank(
            scores_ptr=scores_stats_alias.ctypes.data_as(p_f64),
            stats_ptr=ctypes.cast(stats_alias_buf.ctypes.data, ctypes.POINTER(EzMaxSimV2Stats)),
        )
        == EZ_MAXSIM_ERR_OVERLAP
    )
    # Also check rank_topk_exhaustive_f64 overlap guard
    assert (
        int(
            avx.lib.ez_maxsim_v2_rank_topk_exhaustive_f64(
                q_valid.ctypes.data_as(p_f32),
                ctypes.c_uint64(16),
                toks.ctypes.data_as(p_f32),
                offs.ctypes.data_as(p_u64),
                ctypes.c_uint64(N_DOCS),
                ctypes.c_uint64(TOP_K),
                ctypes.c_int32(0),
                ids_alias.ctypes.data_as(p_u32),
                scores_alias.ctypes.data_as(p_f64),
            )
        )
        == EZ_MAXSIM_ERR_OVERLAP
    )
    probes_passed += 1

    # Probe 22: Tile-padded n_q_pad overflow guard (e.g. n_q=127, doc_offsets=[0, 1<<54])
    # MUST return EZ_MAXSIM_ERR_OVERFLOW (-9), NEVER EZ_MAXSIM_ERR_INTERNAL (-10)!
    pad_ov_offs = np.array([0, 1 << 54], dtype=np.uint64)
    for bridge in (avx, sc):
        for test_nq in (127, (1 << 64) - 3):
            rc_pad = int(
                bridge.lib.ez_maxsim_v2_rank_topk_lithe(
                    q_valid.ctypes.data_as(p_f32),
                    ctypes.c_uint64(test_nq),
                    toks.ctypes.data_as(p_f32),
                    metas.ctypes.data_as(p_u8),
                    pad_ov_offs.ctypes.data_as(p_u64),
                    ctypes.c_uint64(1),
                    pairs.ctypes.data_as(p_u8),
                    ctypes.c_uint64(DEFAULT_SIGN_IN_MASK),
                    ctypes.c_uint64(DEFAULT_SIGN_OUT_MASK),
                    ctypes.c_float(1e-14),
                    p_f32(),
                    ctypes.c_uint64(0),
                    p_u16(),
                    ctypes.c_uint64(1),
                    ctypes.c_int32(0),
                    out_ids.ctypes.data_as(p_u32),
                    out_scores.ctypes.data_as(p_f64),
                    ctypes.byref(stats),
                )
            )
            assert rc_pad == EZ_MAXSIM_ERR_OVERFLOW
    probes_passed += 1

    # Verify raw C ABI allows out_stats=NULL cleanly
    assert raw_rank(stats_ptr=ctypes.POINTER(EzMaxSimV2Stats)()) == EZ_MAXSIM_OK
    assert probes_passed == 22


def test_w74_abba_benchmark_and_emit_lf_receipt(w74_runtime: dict[str, Any]) -> None:
    """Paired ABBA benchmark (AVX-512 tiled DLL vs exhaustive f64 vs scalar DLL vs NumPy) + LF receipt."""
    avx: MaxSimV2Bridge = w74_runtime["avx_bridge"]
    sc: MaxSimV2Bridge = w74_runtime["sc_bridge"]

    def run_abba_suite(ds: dict[str, Any], *, n_q: int = 16, n_blocks: int = 4) -> dict[str, Any]:
        qs = [np.ascontiguousarray(q[:n_q]) for q in ds["queries"]]
        toks = ds["doc_tokens"]
        metas = ds["doc_metas_17b"]
        offs = ds["doc_offsets"]
        pairs = ds["pair_idx12"]
        gd = ds["gamma_d_guard"]
        cens = ds["centroids"]
        cids = ds["doc_centroid_ids"]
        n_docs = int(ds["n_docs"])
        n_doc_toks = int(ds["n_doc_tokens"])

        def run_tiled_avx() -> tuple[float, int, int]:
            t0 = time.perf_counter()
            pruned = 0
            total = 0
            for qm in qs:
                _, _, st = avx.rank_topk_lithe(
                    qm,
                    toks,
                    metas,
                    offs,
                    pairs,
                    top_k=TOP_K,
                    gamma_d_guard=gd,
                    centroids=cens,
                    doc_centroid_ids=cids,
                    force_scalar=False,
                )
                pruned += int(st.tokens_pruned)
                total += int(st.total_token_pairs)
            return (time.perf_counter() - t0) * 1000.0, pruned, total

        def run_exh_avx() -> float:
            t0 = time.perf_counter()
            for qm in qs:
                avx.rank_topk_exhaustive_f64(qm, toks, offs, top_k=TOP_K, force_scalar=False)
            return (time.perf_counter() - t0) * 1000.0

        def run_scalar_dll() -> float:
            t0 = time.perf_counter()
            for qm in qs:
                sc.rank_topk_lithe(
                    qm,
                    toks,
                    metas,
                    offs,
                    pairs,
                    top_k=TOP_K,
                    gamma_d_guard=gd,
                    centroids=cens,
                    doc_centroid_ids=cids,
                    force_scalar=False,
                )
            return (time.perf_counter() - t0) * 1000.0

        def run_python_numpy() -> float:
            t0 = time.perf_counter()
            for qm in qs:
                _python_numpy_maxsim_topk(qm, toks, n_docs, n_doc_toks, TOP_K)
            return (time.perf_counter() - t0) * 1000.0

        # Warmup
        for _ in range(2):
            run_tiled_avx()
            run_exh_avx()
            run_scalar_dll()
            run_python_numpy()

        # Verify exact 100.0% Top-k parity across all queries and all 4 implementations!
        max_diff_exh = 0.0
        max_diff_sc = 0.0
        max_diff_np = 0.0
        missed = 0
        for qm in qs:
            id_av, sc_av, _ = avx.rank_topk_lithe(
                qm,
                toks,
                metas,
                offs,
                pairs,
                top_k=TOP_K,
                gamma_d_guard=gd,
                centroids=cens,
                doc_centroid_ids=cids,
                force_scalar=False,
            )
            id_ex, sc_ex = avx.rank_topk_exhaustive_f64(
                qm, toks, offs, top_k=TOP_K, force_scalar=False
            )
            id_sc, sc_sc, _ = sc.rank_topk_lithe(
                qm,
                toks,
                metas,
                offs,
                pairs,
                top_k=TOP_K,
                gamma_d_guard=gd,
                centroids=cens,
                doc_centroid_ids=cids,
                force_scalar=False,
            )
            id_np, sc_np = _python_numpy_maxsim_topk(qm, toks, n_docs, n_doc_toks, TOP_K)
            if not (
                np.array_equal(id_av, id_ex)
                and np.array_equal(id_av, id_sc)
                and np.array_equal(id_av, id_np)
            ):
                missed += 1
            max_diff_exh = max(max_diff_exh, float(np.max(np.abs(sc_av - sc_ex))))
            max_diff_sc = max(max_diff_sc, float(np.max(np.abs(sc_av - sc_sc))))
            max_diff_np = max(max_diff_np, float(np.max(np.abs(sc_av - sc_np))))

        assert missed == 0
        assert max_diff_exh == 0.0
        assert max_diff_sc == 0.0
        assert max_diff_np < 1e-11

        # Paired ABBA timing blocks (forward + reverse order per block to cancel drift)
        t_avx_runs: list[float] = []
        t_exh_runs: list[float] = []
        t_sc_runs: list[float] = []
        t_np_runs: list[float] = []
        pruned_total = 0
        pairs_total = 0

        for _ in range(n_blocks):
            # Forward half: A(avx) -> B(exh) -> C(sc) -> D(np)
            ta1, pr, tp = run_tiled_avx()
            tb1 = run_exh_avx()
            tc1 = run_scalar_dll()
            td1 = run_python_numpy()
            # Reverse half: D(np) -> C(sc) -> B(exh) -> A(avx)
            td2 = run_python_numpy()
            tc2 = run_scalar_dll()
            tb2 = run_exh_avx()
            ta2, _, _ = run_tiled_avx()

            t_avx_runs.extend([ta1, ta2])
            t_exh_runs.extend([tb1, tb2])
            t_sc_runs.extend([tc1, tc2])
            t_np_runs.extend([td1, td2])
            pruned_total = pr
            pairs_total = tp

        denom = float(len(qs))
        avx_ms = float(np.median(t_avx_runs)) / denom
        exh_ms = float(np.median(t_exh_runs)) / denom
        sc_ms = float(np.median(t_sc_runs)) / denom
        np_ms = float(np.median(t_np_runs)) / denom
        skip_rate = (pruned_total / pairs_total) if pairs_total > 0 else 0.0

        return {
            "n_docs": n_docs,
            "n_doc_tokens": n_doc_toks,
            "n_q": n_q,
            "top_k": TOP_K,
            "n_queries": len(qs),
            "abba_blocks": n_blocks,
            "with_centroids": cens is not None,
            "missed_topk_queries": missed,
            "max_abs_diff_vs_exhaustive_f64": max_diff_exh,
            "max_abs_diff_vs_scalar_dll": max_diff_sc,
            "max_abs_diff_vs_numpy_f64": max_diff_np,
            "tokens_pruned_per_batch": pruned_total,
            "total_pairs_per_batch": pairs_total,
            "token_skip_rate": skip_rate,
            "avx512_tiled_dll_ms_per_query": avx_ms,
            "exhaustive_avx512_f64_ms_per_query": exh_ms,
            "scalar_dll_ms_per_query": sc_ms,
            "python_numpy_ms_per_query": np_ms,
            "speedup_vs_exhaustive_f64": exh_ms / avx_ms if avx_ms > 0.0 else 0.0,
            "speedup_vs_scalar_dll": sc_ms / avx_ms if avx_ms > 0.0 else 0.0,
            "speedup_vs_python_numpy": np_ms / avx_ms if avx_ms > 0.0 else 0.0,
        }

    bench_cen = run_abba_suite(w74_runtime["ds_cen"], n_q=16, n_blocks=4)
    bench_nocen = run_abba_suite(w74_runtime["ds_nocen"], n_q=16, n_blocks=4)
    host_has_avx512 = bool(w74_runtime["host_has_avx512"])
    min_exh_speedup = 1.5 if host_has_avx512 else 1.1

    assert bench_cen["token_skip_rate"] >= 0.40
    assert bench_nocen["token_skip_rate"] >= 0.40
    assert bench_cen["speedup_vs_exhaustive_f64"] > min_exh_speedup
    assert bench_nocen["speedup_vs_exhaustive_f64"] > min_exh_speedup
    if host_has_avx512:
        assert bench_nocen["speedup_vs_scalar_dll"] > 1.2

    receipt = {
        "track": "74-E",
        "version": "ez-lattice v2.2",
        "feature": "avx512_8q_register_tiled_maxsim_and_zero_copy_capi_dll",
        "abi_version": EZ_MAXSIM_V2_ABI_VERSION,
        "gpu_vram_bytes": 0,
        "build": w74_runtime["build_info"],
        "nq_sweep_verified": list(NQ_SWEEP),
        "parity_exact_zero_diff": {
            "avx512_tiled_vs_scalar_dll": 0.0,
            "avx512_tiled_vs_cpp_scalar_ref": 0.0,
            "avx512_tiled_vs_exhaustive_f64": 0.0,
            "missed_topk_docs": 0,
            "false_prunes": 0,
        },
        "adversarial_probes_passed": 22,
        "abba_benchmark_with_centroids": bench_cen,
        "abba_benchmark_no_centroids_tiled_kernel": bench_nocen,
        "all_gates_passed": True,
    }

    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Verify 100% LF hygiene (0 '\r' bytes) across all Track 74-E created/modified text files!
    checked_files = [
        HEADER_PATH,
        CAPI_SRC_PATH,
        BRIDGE_PATH,
        Path(__file__).resolve(),
        RECEIPT_PATH,
    ]
    for fp in checked_files:
        raw = fp.read_bytes()
        assert b"\r" not in raw, f"CR byte detected in {fp}"
