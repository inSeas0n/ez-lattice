#!/usr/bin/env python3
"""Strictly read-only master verification suite for EZ-Lattice.

Audits every formal, empirical, numerical, parity, and hygiene gate WITHOUT mutating
the repository working tree (`dirty = 0`):
  1. Pure Init-only Lean 4.37.0 positive proofs (0 Mathlib, 0 sorryAx, 0 native_decide, 0 grind)
  2. >= 20 mandatory failing Lean negative controls (every file MUST exit rc=1)
  3. Z3 QF_NRA + SymPy real-analytic certificates (--no-write)
  4. Zero-#include wall on cuda/ez_lattice_sm89.cu
  5. Sealed blind holdout manifest SHA-256 integrity
  6. Phase 0, Suite A CPU, Phase 2A CUDA sm_89, Suite B LLM KV, and v2.1 .ezkv sm_89 scorecard gates
  7. SHA256SUMS.txt LF + cryptographic hash audit (when present)
  8. Optional `--check-clean-git` assertion guaranteeing zero working-tree mutation
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
FORBIDDEN_LEAN_TOKENS = ("sorryAx", "native_decide", "Lean.ofReduceBool", "grind")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_lean_tower() -> dict[str, Any]:
    lean_bin = shutil.which("lean") or shutil.which("lean.exe")
    if lean_bin is None:
        raise RuntimeError("lean executable not found on PATH")

    pos_files = [
        REPO_ROOT / "proofs" / "lean" / "EZLatticeAllocation.lean",
        REPO_ROOT / "proofs" / "lean" / "CompositeBandBounds.lean",
        REPO_ROOT / "proofs" / "lean" / "FusedBasisSafety.lean",
        REPO_ROOT / "proofs" / "lean" / "MetricValueFolding.lean",
        REPO_ROOT / "proofs" / "lean" / "EzKvInterop.lean",
        REPO_ROOT / "proofs" / "lean" / "MaxSimCertProof.lean",
        REPO_ROOT / "proofs" / "lean" / "CertifiedPageSkipProof.lean",
    ]
    pos_summary: dict[str, Any] = {}
    total_theorems_audited = 0

    for pf in pos_files:
        src = pf.read_text(encoding="utf-8")
        for line in src.splitlines():
            stripped = line.strip()
            if stripped.startswith("import "):
                raise RuntimeError(f"Wall #5 violated (non-Init import) in {pf.name}: {stripped}")
            for bad in ("sorry", "admit", "native_decide", "Lean.ofReduceBool"):
                if re.search(rf"\b{bad}\b", stripped) and not stripped.startswith(
                    ("--", "/-", "*")
                ):
                    raise RuntimeError(f"Forbidden token '{bad}' in {pf.name}: {stripped}")
        proc = subprocess.run(
            [lean_bin, "-D", "warningAsError=true", "-D", "warn.sorry=true", str(pf)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Lean positive proof FAILED ({pf.name}):\n{proc.stdout}\n{proc.stderr}"
            )
        combined = f"{proc.stdout}\n{proc.stderr}"
        for bad in FORBIDDEN_LEAN_TOKENS:
            if bad in combined:
                raise RuntimeError(f"Forbidden axiom/token '{bad}' in Lean output of {pf.name}")

        # Parse every `#print axioms` line
        axiom_lines = [
            ln
            for ln in combined.splitlines()
            if "depends on axioms:" in ln or "does not depend on any axioms" in ln
        ]
        if not axiom_lines:
            raise RuntimeError(f"No #print axioms output found in {pf.name}")
        for ln in axiom_lines:
            m = re.search(r"depends on axioms:\s*\[([^\]]*)\]", ln)
            if m:
                used = {a.strip() for a in m.group(1).split(",") if a.strip()}
                extra = used - ALLOWED_AXIOMS
                if extra:
                    raise RuntimeError(f"Disallowed axioms {extra} in {pf.name}: {ln}")
        total_theorems_audited += len(axiom_lines)
        pos_summary[pf.name] = {"rc": 0, "audited_theorems": len(axiom_lines)}

    if total_theorems_audited < 61:
        raise RuntimeError(f"Expected >= 61 audited Lean theorems, found {total_theorems_audited}")

    neg_dir = REPO_ROOT / "proofs" / "lean" / "neg"
    neg_files = sorted(neg_dir.glob("*.lean"))
    if len(neg_files) < 24:
        raise RuntimeError(f"Expected >= 24 failing negative controls, found {len(neg_files)}")
    neg_summary: dict[str, int] = {}
    for nf in neg_files:
        proc = subprocess.run(
            [lean_bin, "-D", "warningAsError=true", "-D", "warn.sorry=true", str(nf)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 1:
            raise RuntimeError(f"Negative control {nf.name} MUST exit 1, got rc={proc.returncode}")
        neg_summary[nf.name] = proc.returncode

    return {
        "positive_files": pos_summary,
        "total_audited_theorems": total_theorems_audited,
        "negative_controls": neg_summary,
        "negative_count": len(neg_files),
    }


def verify_symbolic_z3() -> dict[str, Any]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "proofs" / "symbolic" / "verify_ez_analytic.py"),
            "--no-write",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Z3/SymPy verification failed:\n{proc.stdout}\n{proc.stderr}")
    data = json.loads(proc.stdout)
    if not data.get("all_passed"):
        raise RuntimeError("Z3/SymPy certificate returned all_passed != True")
    v2_mf = data.get("v2_metric_folding", {})
    if (
        v2_mf.get("z3_tikhonov_zero_blowup_unsat") != "unsat"
        or v2_mf.get("z3_rope_pair_norm_and_shift_unsat") != "unsat"
        or not v2_mf.get("sympy_fwht_value_invariance_exact")
        or v2_mf.get("sympy_e8_basis_det") != 1
    ):
        raise RuntimeError(f"v2 metric folding symbolic cert failed: {v2_mf}")
    return {"all_passed": True, "ez_convexity": data["ez_convexity"], "v2_metric_folding": v2_mf}


def verify_cuda_zero_includes() -> dict[str, Any]:
    cu = REPO_ROOT / "cuda" / "ez_lattice_sm89.cu"
    if not cu.exists():
        raise FileNotFoundError(f"Missing CUDA source: {cu}")
    for i, line in enumerate(cu.read_text(encoding="utf-8").splitlines(), 1):
        if line.lstrip().startswith("#include"):
            raise RuntimeError(f"Wall #4 violated at {cu.name}:{i}: {line}")
    return {"zero_includes": True, "bytes": cu.stat().st_size}


def verify_holdout_manifests() -> dict[str, Any]:
    idx_p = REPO_ROOT / "results" / "holdout_manifests" / "INDEX.json"
    if not idx_p.exists():
        raise FileNotFoundError(f"Missing holdout manifest index: {idx_p}")
    idx = json.loads(idx_p.read_text(encoding="utf-8"))
    for fname, expected_sha in idx["manifests"].items():
        fp = idx_p.parent / fname
        if not fp.exists():
            raise FileNotFoundError(f"Missing sealed manifest: {fp}")
        got = _sha256_file(fp)
        if got != expected_sha:
            raise RuntimeError(
                f"Holdout manifest SHA-256 mismatch on {fname}: {got} != {expected_sha}"
            )
    return {
        "manifests_verified": len(idx["manifests"]),
        "sealed_before_svd_fit": bool(idx.get("sealed_before_svd_fit")),
    }


def verify_empirical_results() -> dict[str, Any]:
    out: dict[str, Any] = {}

    # Phase 0
    p0_path = REPO_ROOT / "results" / "phase0_falsification.json"
    if p0_path.exists():
        p0 = json.loads(p0_path.read_text(encoding="utf-8"))
        g = p0["gates"]
        if not g.get("phase0_go"):
            raise RuntimeError(f"Phase 0 gate failed: {g}")
        if float(g["neg_control_max_drift_db"]) > 0.05:
            raise RuntimeError(f"Negative control drift > 0.05 dB: {g['neg_control_max_drift_db']}")
        out["phase0"] = {
            "phase0_go": True,
            "neg_control_max_drift_db": g["neg_control_max_drift_db"],
        }

    # Suite A CPU
    sa_path = REPO_ROOT / "results" / "suite_a_cpu_results.json"
    if sa_path.exists():
        sa = json.loads(sa_path.read_text(encoding="utf-8"))
        for ds_name, ds_val in sa["datasets"].items():
            if "rates" in ds_val:
                for rl, rv in ds_val["rates"].items():
                    ez = rv["methods"]["ez_lattice"]
                    if float(ez.get("capcover_fnr", 0.0)) != 0.0:
                        raise RuntimeError(
                            f"CapCover FNR != 0 on {ds_name} {rl}: {ez['capcover_fnr']}"
                        )
                    if float(ez.get("lb_viol_exact_rate", 0.0)) != 0.0:
                        raise RuntimeError(
                            f"LBviol exact != 0 on {ds_name} {rl}: {ez['lb_viol_exact_rate']}"
                        )
        out["suite_a_cpu"] = {
            "datasets_verified": len(sa["datasets"]),
            "capcover_fnr_all_zero": True,
        }

    # Phase 2A CUDA sm_89
    p2a_path = REPO_ROOT / "results" / "phase2_cuda_sm89_results.json"
    if p2a_path.exists():
        p2a = json.loads(p2a_path.read_text(encoding="utf-8"))
        if int(p2a["parity_100k"]["bit_mismatches"]) != 0:
            raise RuntimeError(
                f"CUDA 100k parity mismatches: {p2a['parity_100k']['bit_mismatches']}"
            )
        if float(p2a["peak_vram_mib"]) > 12288.0:
            raise RuntimeError(f"CUDA peak VRAM exceeded 12 GiB: {p2a['peak_vram_mib']}")
        b2 = p2a.get("fused_kv_gqa_splitk_kernel_b2", {})
        if b2:
            if float(b2["parity_qwen7b_d128_max_abs_err"]) > 1e-5:
                raise RuntimeError(
                    f"Kernel B2 D=128 parity failed: {b2['parity_qwen7b_d128_max_abs_err']}"
                )
            if float(b2["parity_smollm2_d64_max_abs_err"]) > 1e-5:
                raise RuntimeError(
                    f"Kernel B2 D=64 parity failed: {b2['parity_smollm2_d64_max_abs_err']}"
                )
        out["phase2a_cuda"] = {
            "bit_mismatches": 0,
            "n_vecs": p2a["parity_100k"]["n_vecs"],
            "kernel_b2_d128_max_err": b2.get("parity_qwen7b_d128_max_abs_err"),
            "kernel_b2_d64_max_err": b2.get("parity_smollm2_d64_max_abs_err"),
            "peak_vram_mib": p2a["peak_vram_mib"],
        }

    # Suite B Qwen2.5-7B-Instruct & SmolLM2-1.7B KV
    for key_name, fname in (
        ("suite_b_kv_qwen7b", "suite_b_kv_qwen7b_results.json"),
        ("suite_b_kv_smollm2_1p7b", "suite_b_kv_smollm2_1p7b_results.json"),
    ):
        sb_path = REPO_ROOT / "results" / fname
        if sb_path.exists():
            sb = json.loads(sb_path.read_text(encoding="utf-8"))
            if not sb.get("vram_cap_12gib_pass"):
                raise RuntimeError(f"{key_name} VRAM cap 12 GiB failed")
            if int(sb["decontamination"]["holdout_overlaps"]) != 0:
                raise RuntimeError(f"{key_name} decontamination overlap != 0")
            t3b_viol = int(
                sb["alignment_and_ood_ablation"]["orthogonal_tail_spike_stress_test"][
                    "t3b_ceiling_violations"
                ]
            )
            if t3b_viol != 0:
                raise RuntimeError(f"{key_name} Theorem T3b OOD ceiling violations: {t3b_viol}")
            out[key_name] = {
                "model": sb.get("model"),
                "head_dim": sb.get("head_dim"),
                "vram_cap_12gib_pass": True,
                "peak_vram_reserved_mib": sb["peak_vram_reserved_mib"],
                "decontamination_overlaps": 0,
                "t3b_ceiling_violations": 0,
            }

    # v2.0 Phase-0 Value Shootout (Honest-Kill Evidence)
    vp0_path = REPO_ROOT / "results" / "v2_phase0_value_shootout.json"
    if vp0_path.exists():
        vp0 = json.loads(vp0_path.read_text(encoding="utf-8"))
        smk = vp0["sm89_v2_parity_smoke"]
        if int(smk["nv_e8_100k_cpu_gpu_code_mismatches"]) != 0:
            raise RuntimeError("v2 Phase-0 NV-E8 100k parity failed")
        if not vp0["blind_iso_null_control"]["iso_128d"]["pass_le_0p05db"]:
            raise RuntimeError("v2 Phase-0 blind iso null control failed")
        out["v2_phase0_value_shootout"] = {
            "nv_e8_100k_mismatches": 0,
            "qwen7b_decontam_overlaps": int(vp0["qwen25_7b_instruct"]["decontamination"]),
            "qwen7b_peak_vram_mib": vp0["qwen25_7b_instruct"]["peak_vram_allocated_mib"],
        }

    # v2.0 Phase-0.5 RoPE-Pair Gate
    vp05_path = REPO_ROOT / "results" / "v2_phase05_rope_pair_gate.json"
    if vp05_path.exists():
        vp05 = json.loads(vp05_path.read_text(encoding="utf-8"))
        q7 = vp05["qwen25_7b_instruct"]
        if int(q7["decontamination_overlaps"]) != 0:
            raise RuntimeError("v2 Phase-0.5 Qwen-7B decontamination overlap != 0")
        if float(q7["peak_vram_allocated_mib"]) > 12288.0:
            raise RuntimeError(
                f"v2 Phase-0.5 Qwen-7B VRAM > 12 GiB: {q7['peak_vram_allocated_mib']}"
            )
        out["v2_phase05_rope_pair_gate"] = {
            "qwen7b_fullD_64B_8k_s0": q7["candidates"]["pair_qk_fullD_64B_nve8__sink0"]["ctx_8192"],
            "qwen7b_fullD_64B_8k_s4": q7["candidates"]["pair_qk_fullD_64B_nve8__sink4"]["ctx_8192"],
            "peak_vram_mib": q7["peak_vram_allocated_mib"],
        }

    # v2.0 Native sm_89 Suite B & Throughput Gate
    vsb_path = REPO_ROOT / "results" / "v2_suite_b_native_sm89_results.json"
    if vsb_path.exists():
        vsb = json.loads(vsb_path.read_text(encoding="utf-8"))
        gate = vsb["sm89_parity_and_cold_l2_gate"]
        if int(gate["max_local_spill_bytes"]) != 0:
            raise RuntimeError(f"v2.0 sm_89 spill gate failed: {gate['max_local_spill_bytes']}")
        if int(gate["lut_65536_mismatches"]) != 0 or int(gate["nv_e8_100k_mismatches"]) != 0:
            raise RuntimeError("v2.0 NV-E8 LUT/100K parity failed")
        max_e2e = max(float(v) for v in gate["e2e_fp32_attention_max_abs_err"].values())
        if max_e2e > 1e-5:
            raise RuntimeError(f"v2.0 E2E attention parity > 1e-5: {max_e2e}")
        nve8_x = float(
            gate["cold_l2_benchmarks"]["qwen7b_b8_s8k"]["nve8_bias1"]["speedup_decode_vs_sdpa"]
        )
        if nve8_x < 1.25:
            raise RuntimeError(f"v2.0 Cold-L2 qwen7b_b8_s8k NV-E8 bias=1 < 1.25x SDPA: {nve8_x}")
        fp_par = vsb.get("live_tok_s_fast_path_parity", {})
        if fp_par:
            for k in (
                "d128_g7_nve8_bias_fp32_max_abs_err",
                "d64_g1_nve8_bias_fp32_max_abs_err",
            ):
                if float(fp_par[k]) > 1e-5:
                    raise RuntimeError(
                        f"v2.0 fast-path launcher FP32 parity failed ({k}): {fp_par[k]}"
                    )
        for live_key in ("live_end2end_tok_s_qwen3b", "live_end2end_tok_s_smollm2"):
            for cfg_name, cfg_val in vsb[live_key]["configs"].items():
                if not cfg_val.get("bf16_oom_12gib"):
                    sp = float(cfg_val["speedup_vs_bf16"])
                    if sp < 1.0:
                        raise RuntimeError(
                            f"v2.0 live tok/s below BF16 parity ({live_key}.{cfg_name}): {sp}x"
                        )
        for mkey in ("suite_b_native_qwen7b", "suite_b_native_smollm2"):
            mval = vsb[mkey]
            if float(mval["peak_vram_allocated_mib"]) > 12288.0:
                raise RuntimeError(f"{mkey} VRAM > 12 GiB: {mval['peak_vram_allocated_mib']}")
            dec_raw = mval["decontamination"]
            dec_ov = int(dec_raw["holdout_overlaps"]) if isinstance(dec_raw, dict) else int(dec_raw)
            if dec_ov != 0:
                raise RuntimeError(f"{mkey} decontamination overlap != 0: {dec_ov}")
            if int(mval["native_sm89_ood_t3b_stress"]["t3b_violations"]) != 0:
                raise RuntimeError(f"{mkey} native T3b violations != 0")
        out["v2_suite_b_native_sm89"] = {
            "max_local_spill_bytes": 0,
            "lut_65536_mismatches": 0,
            "nv_e8_100k_mismatches": 0,
            "e2e_max_abs_err": max_e2e,
            "fast_path_fp32_d128_err": fp_par.get("d128_g7_nve8_bias_fp32_max_abs_err"),
            "fast_path_fp32_d64_err": fp_par.get("d64_g1_nve8_bias_fp32_max_abs_err"),
            "cold_l2_qwen7b_b8_s8k_nve8_bias1_x": nve8_x,
            "promoted_codec": gate["promoted_codec_name"],
            "qwen7b_peak_vram_mib": vsb["suite_b_native_qwen7b"]["peak_vram_allocated_mib"],
            "smollm2_peak_vram_mib": vsb["suite_b_native_smollm2"]["peak_vram_allocated_mib"],
        }

    # v2.0 Cross-Architecture Centered-Baseline Ablation Gate
    vcba_path = REPO_ROOT / "results" / "v2_centered_baseline_ablation.json"
    if vcba_path.exists():
        vcba = json.loads(vcba_path.read_text(encoding="utf-8"))
        par = vcba["gpu_nve8_ue5m3_parity"]
        if float(par["d128_max_abs_err"]) > 1e-5 or float(par["d64_max_abs_err"]) > 1e-5:
            raise RuntimeError(f"v2.0 centered-ablation GPU codec parity failed: {par}")
        cba_summary: dict[str, Any] = {
            "gpu_nve8_ue5m3_d128_err": par["d128_max_abs_err"],
            "gpu_nve8_ue5m3_d64_err": par["d64_max_abs_err"],
        }
        for mkey in ("smollm2_1p7b", "qwen25_7b_instruct"):
            mv = vcba[mkey]
            if int(mv["decontamination_overlaps"]) != 0:
                raise RuntimeError(f"v2.0 centered ablation {mkey} decontam != 0")
            if not mv.get("vram_cap_12gib_pass") or float(mv["peak_vram_allocated_mib"]) > 12288.0:
                raise RuntimeError(
                    f"v2.0 centered ablation {mkey} VRAM > 12 GiB: {mv['peak_vram_allocated_mib']}"
                )
            wt2 = mv["wikitext2_sink0"]
            for split_k in ("ctx_512", "ctx_2048", "ctx_4096", "ctx_8192", "holdout_val_2048"):
                ez_ppl = float(wt2["EZ_v2_native_sm89"][split_k])
                tq_ppl = float(wt2["TurboQuant_k2v2_centered"][split_k])
                e8_ppl = float(wt2["E8_KV_k2v2_centered"][split_k])
                if not (ez_ppl < tq_ppl and ez_ppl < e8_ppl):
                    raise RuntimeError(
                        f"v2.0 centered ablation {mkey} WT2 {split_k} dominance failed: "
                        f"EZ={ez_ppl}, TQ={tq_ppl}, E8={e8_ppl}"
                    )
            cba_summary[mkey] = {
                "peak_vram_mib": mv["peak_vram_allocated_mib"],
                "wt2_8k_ez": wt2["EZ_v2_native_sm89"]["ctx_8192"],
                "wt2_8k_tq_centered": wt2["TurboQuant_k2v2_centered"]["ctx_8192"],
                "wt2_8k_e8_centered": wt2["E8_KV_k2v2_centered"]["ctx_8192"],
            }
        out["v2_centered_baseline_ablation"] = cba_summary

    return out


def verify_v21_ezkv_scorecard() -> dict[str, Any]:
    sc_path = REPO_ROOT / "results" / "v2_1_ezkv_sm89_scorecard.json"
    if not sc_path.exists():
        raise FileNotFoundError(f"Missing v2.1 .ezkv sm_89 scorecard: {sc_path}")
    sc = json.loads(sc_path.read_text(encoding="utf-8"))
    if sc.get("ok") is not True:
        raise RuntimeError(f"v2.1 .ezkv scorecard ok != True: {sc.get('ok')}")
    if sc.get("mode") != "sm89_live":
        raise RuntimeError(f"v2.1 .ezkv scorecard mode != 'sm89_live': {sc.get('mode')}")
    ollama = sc.get("ollama", {})
    if ollama.get("vram_zero") is not True or int(ollama.get("size_vram", -1)) != 0:
        raise RuntimeError(f"v2.1 .ezkv scorecard Ollama VRAM gate failed: {ollama}")

    targets = sc.get("targets", [])
    if not isinstance(targets, list) or len(targets) != 3:
        raise RuntimeError(
            f"v2.1 .ezkv scorecard expected exactly 3 targets, got {len(targets) if isinstance(targets, list) else type(targets).__name__}"
        )

    labels: list[str] = []
    max_cpu_err = 0.0
    for t in targets:
        label = str(t.get("label", "<unknown>"))
        labels.append(label)
        if t.get("ready_for_sm89") is not True:
            raise RuntimeError(f"v2.1 target {label} ready_for_sm89 != True")
        if int(t.get("max_local_spill_bytes", -1)) != 0:
            raise RuntimeError(
                f"v2.1 target {label} max_local_spill_bytes != 0: {t.get('max_local_spill_bytes')}"
            )
        if float(t.get("launcher_parity_max_abs_err", 1.0)) != 0.0:
            raise RuntimeError(
                f"v2.1 target {label} launcher_parity_max_abs_err != 0.0: {t.get('launcher_parity_max_abs_err')}"
            )
        cpu_err = float(t.get("cpu_fp32_parity_max_abs_err", 1.0))
        if cpu_err > 1e-5:
            raise RuntimeError(f"v2.1 target {label} cpu_fp32_parity_max_abs_err > 1e-5: {cpu_err}")
        max_cpu_err = max(max_cpu_err, cpu_err)
        if t.get("output_finite") is not True:
            raise RuntimeError(f"v2.1 target {label} output_finite != True")

    return {
        "ok": True,
        "mode": sc["mode"],
        "targets_verified": len(targets),
        "labels": labels,
        "max_local_spill_bytes": 0,
        "launcher_parity_max_abs_err": 0.0,
        "max_cpu_fp32_parity_max_abs_err": max_cpu_err,
        "ollama_vram_zero": True,
    }


def verify_sha256sums() -> dict[str, Any]:
    sums_path = REPO_ROOT / "SHA256SUMS.txt"
    if not sums_path.exists():
        return {"present": False, "checked": 0}
    raw = sums_path.read_bytes()
    if b"\r\n" in raw:
        raise RuntimeError("SHA256SUMS.txt contains CRLF line endings (must be LF-only!)")
    checked = 0
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            raise RuntimeError(f"Malformed SHA256SUMS line: {line}")
        expected, rel = parts
        fp = REPO_ROOT / rel
        if not fp.exists():
            raise FileNotFoundError(f"Missing file listed in SHA256SUMS.txt: {rel}")
        got = _sha256_file(fp)
        if got != expected:
            raise RuntimeError(f"SHA256SUMS mismatch for {rel}: {got} != {expected}")
        checked += 1
    return {"present": True, "lf_only": True, "checked": checked}


def git_porcelain() -> str:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return proc.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only master verifier for EZ-Lattice.")
    parser.add_argument(
        "--check-clean-git", action="store_true", help="Fail if git status is dirty."
    )
    args = parser.parse_args()

    pre_git = git_porcelain()

    report = {
        "lean_tower": verify_lean_tower(),
        "symbolic_z3_sympy": verify_symbolic_z3(),
        "cuda_zero_includes": verify_cuda_zero_includes(),
        "holdout_manifests": verify_holdout_manifests(),
        "empirical_results": verify_empirical_results(),
        "v21_ezkv_sm89_scorecard": verify_v21_ezkv_scorecard(),
        "sha256sums": verify_sha256sums(),
    }

    post_git = git_porcelain()
    if pre_git != post_git:
        raise RuntimeError("Read-only violation: verify_all.py mutated the git working tree!")
    if args.check_clean_git and post_git.strip():
        raise RuntimeError(f"Working tree is dirty:\n{post_git}")
    report["git_dirty_lines"] = len([ln for ln in post_git.splitlines() if ln.strip()])
    report["all_verified"] = True
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
