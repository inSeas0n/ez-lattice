# EZ-Lattice Architecture & Formal Proof Index

This document details the offline spectral calibration pipeline, metadata-exact Extended-Zador (EZ) mixed-lattice bin-packing solver, bare-metal C++20 `AVX-512+GFNI+VBMI` and zero-header CUDA `sm_89` kernels, LLM KV alignment/OOD guard, and Pillar I Lean 4.37.0 + Z3/SymPy proof tower.

## 1. Unified Physical Insight

Isotropic algebraic lattice quantizers (`E₈`, `BW₁₆`, Golay `𝒢₂₄`, Leech `Λ₂₄`) apply a random Haar rotation before quantizing every coordinate block at a uniform bitrate. That rotation equalizes variances so spherical shaping achieves `+0.654` to `+1.03 dB`, but it destroys spectral anisotropy. Real neural embeddings (GIST-1M `r_eff = 5.45`, Hippo-768d `r_eff = 13.17`, OpenAI-1536d `r_eff = 388.6`) and post-RoPE LLM Key caches (`r_eff = 1.0..22.2`) exhibit steep eigenvalue decay where variance homogenization incurs a Schur-Horn / AM-GM penalty of `4.8` to `33.0 dB`.

EZ-Lattice replaces random global rotation with a single offline-fused orthogonal operator that preserves spectral ordering across variable-rate lattice bands while equalizing variances strictly *within* each lattice band:

```text
Offline Calibration (Train Split / Decontaminated Corpus Only):
  X_tr -> Ledoit-Wolf Cov -> SVD / Query-Weighted Basis U_act
       -> Metadata-Exact EZ DP (24-codec algebraic palette; bills payload + f16 + OOD bits)
       -> Zero-Padding Band Equalizers H_b (WHT for 2^k, DCT-II for arbitrary w)
       -> Fused Orthogonal Operator P_EZ = blkdiag(I_r, H_1, ..., H_M) U_act^T
          (For LLM Values: folded offline into W_V and W_O -> 0 online rotation FLOPs)

Online Execution (0 B Learned Codebook RAM):
  ANNS / MaxSim: Stage-1 Primary Slab (Tile-32 SoA + UCB_1)
                 -> Covering-Bound Pruner (DeterministicCS or SphericalWilson)
                 -> Stage-2 Secondary Slab (GFNI G_24 / Leech / E_8) + Exact Rerank
  LLM KV Decode: GQA-Fused Zero-LUT Split-K Kernel (sm_89 NVRTC)
                 + Zero-Matvec Pythagorean OOD Tail Guard (||z_tail||^2 = ||x||^2 - ||P_EZ x||^2)
```

## 2. Offline Spectral Calibration & Metadata-Exact DP (`src/ez_lattice/planner.py`)

1. **Ledoit-Wolf Analytical Shrinkage:** Shrinks the sample covariance toward a scaled identity via closed-form `α_LW in [0, 1]`. On isotropic `N(0, I)` vectors, `α_LW -> 1.0000` and train-only cross-validation collapses cleanly to a uniform-rate lattice (`<= 0.0047 dB` blind-holdout drift).
2. **Metadata-Exact Extended-Zador (EZ) Dynamic Program:** Partitions `D` spectral coordinates into contiguous bands assigned from a calibrated 24-codec zero-codebook palette (`DROP_0b`, `TopScalar_{4,8}b`, `Scalar{2,4}b`, `E8Q`, `NV/HNV-E8`, `NR16`, `NV/HNV-BW16`, `GolayG8`, `GolayG24`, `LeechShape3`, `TwoGolay`, `NV/HNV-Leech24`). Every candidate band bills **100%** of its per-vector payload bits, per-block adaptive bits, 16-bit float16 band scale, and amortized OOD guard bytes.
3. **Zero-Padding Orthogonal Band Equalizers:** Equalizes coordinate variances inside each band via Sylvester Walsh-Hadamard transforms (when band width is a power of two) or orthonormal DCT-II (for arbitrary widths `w`), fused offline into `P_EZ` without zero-padding waste.
4. **Offline Value Folding (`W_V` / `W_O`):** Because attention applies `W_O (softmax(QK^T / sqrt(D)) V)`, multiplying `W_V` on the left by `P_EZ` and `W_O` on the right by `P_EZ^T` incurs **zero online rotation FLOPs** on the LLM Value cache.

## 3. Bare-Metal C++20 SIMD & Zero-Header CUDA `sm_89` Engines

- **Header-Only C++20 Split-Slab Scanner (`include/ez_lattice/`):**
  - Compiles bit-identically across `SCALAR`, `AVX2`, and `AVX-512+GFNI+VBMI` (`-ffp-contract=off` / `/fp:precise`), verified with `0` bit mismatches across `100,003` vectors × `9` codecs on both `DeterministicCS` and Euclidean `SphericalWilson` envelopes.
  - **Split-Slab Tile-32 SoA Layout:** Stores Stage-1 high-energy bands contiguously so Stage-1 pruning (`98.58%`–`99.93%` on OpenAI-1536d / GIST-1M) avoids touching Stage-2 DRAM slabs.
  - **SiftMax & CapCover (`include/ez_lattice/maxsim_capcover.hpp`):** Progressive multi-vector ColBERT MaxSim document pruner and guaranteed zero-false-negative (`0.0000` exact CS FNR) semantic threshold filter.
- **Zero-`#include` CUDA `sm_89` NVRTC Suite (`cuda/ez_lattice_sm89.cu`):**
  - Strictly zero `#include` directives (enforced mechanically by `scripts/verify_all.py` and `tests/test_ez_lattice.py`).
  - **Kernel A (ANNS):** Cold-L2 1M Split-Slab scanner (`3.31 Bv/s`, `3,312.4 QPS`, `0.302 ms`, `0` bit mismatches vs. CPU across `100,003` vectors × `9` codecs).
  - **Kernel B2 (`NvrtcTorchBridge` GQA-Fused Zero-LUT Split-K KV Decode):** Compile-time specialized over `(G, HD)` with zero `.local` spills, split `s_red_max`/`s_red_sum` shared reductions, and exact FP32 parity (`6.52e-9` for `28Q/4KV, D=128`; `7.68e-9` for `32Q/32KV, D=64`).

## 4. Alignment-Preserving LLM KV & Pythagorean OOD Guard

- **Top-`r` Outlier Protection:** Preserves top principal Key modes (including safety/refusal subspace directions) at high scalar precision while compressing mid-rank bands with `E₈`/`BW₁₆` and dropping noise tails.
- **Zero-Matvec Pythagorean OOD Tail Guard:** Computes exact dropped-tail energy via `‖z_tail‖₂² = ‖x‖₂² - ‖P_EZ x‖₂²` without storing or multiplying by `U_tail`. Whenever `‖z_tail‖₂² > τ_OOD`, the token triggers a bounded INT8 tail fallback, enforcing Theorem T3b (`0 / 256` ceiling violations on orthogonal spike stress tests; `183.2×` lower max logit error on `Qwen2.5-7B-Instruct`).

## 5. Pillar I Formal Proof Tower (Lean 4.37.0 + Z3/SymPy)

All positive Lean files compile with `lean -D warningAsError=true -D warn.sorry=true`, **0 Mathlib imports**, **0 `sorryAx`**, **0 `native_decide`**, and **0 `grind`**, audited via `#print axioms` inside `scripts/verify_all.py`.

| Artifact | Scope & Key Theorems | Audited Count |
| :--- | :--- | :--- |
| [`proofs/lean/EZLatticeAllocation.lean`](../proofs/lean/EZLatticeAllocation.lean) | Schur-Horn / AM-GM spectral distortion bound, metadata-exact bit-budget feasibility, finite-`D` split payback floor, isotropic collapse optimality | **7 theorems** |
| [`proofs/lean/CompositeBandBounds.lean`](../proofs/lean/CompositeBandBounds.lean) | Composite-band deterministic Cauchy-Schwarz UCB, Euclidean `l2 <= l1` tightness, Split-Slab two-stage pruning soundness, SiftMax MaxSim upper bound, CapCover zero-FNR | **12 theorems** |
| [`proofs/lean/FusedBasisSafety.lean`](../proofs/lean/FusedBasisSafety.lean) | Offline `W_V`/`W_O` orthogonal folding exactness, Pre-RoPE orthogonal centering invariance, Pythagorean zero-matvec tail energy, Theorem T3b OOD logit ceiling, Split-K online-softmax weighted merge exactness | **10 theorems** |
| [`proofs/lean/neg/`](../proofs/lean/neg/) | 9 adversarial negative controls (`neg_dropped_tail_cs`, `neg_free_metadata_rate`, `neg_iso_beats_svd`, `neg_l2_exceeds_l1`, `neg_missing_bonferroni`, `neg_nonorth_fold_drift`, `neg_rope_nonorth_drift`, `neg_splitk_unweighted_bias`, `neg_unclamped_ood_spike`) | **9/9 fail `rc=1`** |
| [`proofs/symbolic/verify_ez_analytic.py`](../proofs/symbolic/verify_ez_analytic.py) | Z3 `QF_NRA` UNSAT proofs (EZ convexity, Schur-Horn AM-GM, T3b OOD ceiling + 2 SAT counterexamples) + SymPy exact Voronoi covering ratios (`G(E₈) = 929/12960`, `+0.6541 dB`) + metadata-exact lower-hull codec audit | **`all_passed: true`** |
