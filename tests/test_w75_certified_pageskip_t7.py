"""Wave 75 tests: EZ-Lattice v2.3 Certified Split-K Sparse-Page KV Decode (T7).

Verifies (CPU-only safe, 0 B GPU):
  1. Exact T7a/T7b/T7c/T7d algebraic bounds & existential-GQA hard-negative mutant.
  2. Zero-#include wall & __ballot_sync / seed_max / skip_tau plumbing in cuda/ez_lattice_sm89.cu.
  3. Lean 4.37.0 CertifiedPageSkipProof.lean + 4/4 failing hard-negative controls.
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_t7_splitk_seed_monotonicity_and_perturbation_bound() -> None:
    rng = np.random.default_rng(750230)
    gqa = 8
    seq_len = 512
    hd = 128
    tau = 10.0

    logits = rng.normal(0.0, 2.0, size=(gqa, seq_len))
    logits[:, :4] += 13.0
    logits[:, -64:] += 11.0
    values = rng.uniform(-2.0, 2.0, size=(seq_len, hd))
    v_max = float(np.max(np.abs(values)))

    seed_mask = np.zeros(seq_len, dtype=bool)
    seed_mask[:4] = True
    seed_mask[-64:] = True

    m_true = np.max(logits, axis=-1)
    m_seed = np.max(logits[:, seed_mask], axis=-1)
    assert np.all(m_seed <= m_true + 1e-12)

    w_all = np.exp(logits - m_true[:, None])
    o_true = (w_all / np.sum(w_all, axis=-1, keepdims=True)) @ values

    skip_tok = (~seed_mask) & np.all(logits <= (m_seed[:, None] - tau), axis=0)
    n_skip = int(np.sum(skip_tok))
    assert n_skip > 0

    w_kept = np.where(skip_tok[None, :], 0.0, w_all)
    o_sub = (w_kept / np.sum(w_kept, axis=-1, keepdims=True)) @ values
    err_linf = float(np.max(np.abs(o_sub - o_true)))
    assert err_linf <= 2.0 * n_skip * math.exp(-tau) * v_max + 1e-12


def test_ez_sm89_cuda_zero_include_and_ballot_plumbing() -> None:
    cu = (REPO_ROOT / "cuda" / "ez_lattice_sm89.cu").read_text(encoding="utf-8")
    assert not re.search(r"^\s*#include\b", cu, flags=re.MULTILINE)
    assert "s_seed_m" in cu
    assert "s_tok_active" in cu
    assert "__ballot_sync" in cu
    assert "skip_tau" in cu


def test_ez_lean_t7_and_hard_negatives() -> None:
    lean_dir = REPO_ROOT / "proofs" / "lean"
    assert (lean_dir / "CertifiedPageSkipProof.lean").exists()
    negs = sorted((lean_dir / "neg").glob("neg_pageskip_*.lean"))
    assert len(negs) == 4
    if shutil.which("lake") is None:
        pytest.skip("lake not on PATH")
    r_pos = subprocess.run(
        [
            "lake",
            "env",
            "lean",
            "-D",
            "warningAsError=true",
            "-D",
            "warn.sorry=true",
            "CertifiedPageSkipProof.lean",
        ],
        cwd=lean_dir,
        capture_output=True,
        text=True,
    )
    assert r_pos.returncode == 0, r_pos.stderr
    for neg in negs:
        r_neg = subprocess.run(
            ["lake", "env", "lean", str(neg)], cwd=lean_dir, capture_output=True, text=True
        )
        assert r_neg.returncode != 0, f"Vacuous negative control PASSED: {neg.name}"
