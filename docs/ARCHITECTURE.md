# EZ-Lattice (`v2.0.0`) Architecture & Formal Proof Index

This document details the offline spectral calibration pipeline, metadata-exact Extended-Zador (EZ) mixed-lattice bin-packing solver, v2.0 Honest-Kill Value architecture and whole-pair RoPE `R_m·μ_k` separation, bare-metal C++20 `AVX-512+GFNI+VBMI` and 16 zero-spill zero-header CUDA `sm_89` kernels + pre-bound host launchers, LLM KV alignment/OOD guard, and Pillar I 43-theorem Lean 4.37.0 + Z3/SymPy proof tower.

## 1. Unified Physical Insight

Isotropic algebraic lattice quantizers (`E₈`, `BW₁₆`, Golay `𝒢₂₄`, Leech `Λ₂₄`) apply a random Haar rotation before quantizing every coordinate block at a uniform bitrate. That rotation equalizes variances so spherical shaping achieves `+0.654` to `+1.03 dB`, but it destroys spectral anisotropy. Real neural embeddings (GIST-1M `r_eff = 5.45`, Hippo-768d `r_eff = 13.17`, OpenAI-1536d `r_eff = 388.6`) and post-RoPE LLM Key caches (`r_eff = 1.0..22.2`) exhibit steep eigenvalue decay where variance homogenization incurs a Schur-Horn / AM-GM penalty of `4.8` to `33.0 dB`.

EZ-Lattice replaces random global rotation with a single offline-fused orthogonal operator that preserves spectral ordering across variable-rate lattice bands while equalizing variances strictly *within* each lattice band:

```text
Offline Calibration (Train Split / Decontaminated Corpus Only):
  X_tr -> Ledoit-Wolf Cov -> SVD / Query-Weighted Basis U_act
       -> Metadata-Exact EZ DP (24-codec algebraic palette; bills payload + f16 + OOD bits)
       -> Zero-Padding Band Equalizers H_b (WHT for 2^k, DCT-II for arbitrary w)
       -> Fused Orthogonal Operator P_EZ = blkdiag(I_r, H_1, ..., H_M) U_act^T
          (v2.0 LLM KV: Whole-Pair RoPE Keys + exact R_m*mu_k; Values use on-chip FWHT + NV-E8 + UE5M3 -> 0 weight mutation)

Online Execution (0 B Learned Codebook RAM):
  ANNS / MaxSim: Stage-1 Primary Slab (Tile-32 SoA + UCB_1)
                 -> Covering-Bound Pruner (DeterministicCS or SphericalWilson)
                 -> Stage-2 Secondary Slab (GFNI G_24 / Leech / E_8) + Exact Rerank
  LLM KV Decode: Native Paged sm_89 v2 (k_ez_kv_quant_append_v2 + 12 GQA-Fused Kernels + Split-K Reduce)
                 + Pre-Bound Zero-Copy ctypes Host Launchers (QuantAppendLauncherV2 / GqaDecodeLauncherV2)
                 + Zero-Matvec Pythagorean OOD Tail Guard (||z_tail||^2 = ||x||^2 - ||P_EZ x||^2)
```

## 2. Offline Spectral Calibration & Metadata-Exact DP (`src/ez_lattice/planner.py`)

1. **Ledoit-Wolf Analytical Shrinkage:** Shrinks the sample covariance toward a scaled identity via closed-form `α_LW in [0, 1]`. On isotropic `N(0, I)` vectors, `α_LW -> 1.0000` and train-only cross-validation collapses cleanly to a uniform-rate lattice (`<= 0.0047 dB` blind-holdout drift).
2. **Metadata-Exact Extended-Zador (EZ) Dynamic Program:** Partitions `D` spectral coordinates into contiguous bands assigned from a calibrated 24-codec zero-codebook palette (`DROP_0b`, `TopScalar_{4,8}b`, `Scalar{2,4}b`, `E8Q`, `NV/HNV-E8`, `NR16`, `NV/HNV-BW16`, `GolayG8`, `GolayG24`, `LeechShape3`, `TwoGolay`, `NV/HNV-Leech24`). Every candidate band bills **100%** of its per-vector payload bits, per-block adaptive bits, float16 / `UE5M3` scales, and amortized OOD guard bytes.
3. **Zero-Padding Orthogonal Band Equalizers:** Equalizes coordinate variances inside each band via Sylvester Walsh-Hadamard transforms (when band width is a power of two) or orthonormal DCT-II (for arbitrary widths `w`), fused offline into `P_EZ` without zero-padding waste.
4. **v2.0 Honest Kill of Offline `W_V`/`W_O` Value Splitting & Page-16 Scales (`v2_phase0_value_shootout.json`):** Although `W_O`-metric Tikhonov folding is algebraically exact (`MetricValueFolding.lean`), empirical shootout across 13 Value codecs on `Qwen2.5-7B-Instruct`, `Qwen2.5-3B`, and `SmolLM2-1.7B` proved that splitting flat Value spectra drops `W_O`-SQNR by `-1.00 dB` (`10.43 -> 9.43 dB`) and Page-16 shared scales explode `SmolLM2` WT2-8K PPL (`10.32 -> 61.88`). EZ-Lattice `v2.0.0` kills both and locks Values to uniform on-chip FWHT + shift-covariant bijective `NV-E8` (`65,536` unique cosets) + 1-byte per-token `UE5M3` scales (`0` model weight mutations, `0` inner-loop rotation FLOPs).
5. **v2.0 Whole-Pair RoPE-Invariant Key Allocation & Exact `R_m·μ_k` Separation (`v2_phase05_rope_pair_gate.json`):** Splitting rotary pairs `(j, j + D/2)` across bands breaks rotational invariance (`PPL = 338–7,432`). Keeping pairs intact and scoring by `E[‖q_{j,pair}‖₂ ‖k_{j,pair}‖₂]` yields exact `64.00 B/tok/head` (`8.000×` on `D=128`: `16` INT4 + `48` `NV-E8` + `64` `E8Q` Keys, `128` `NV-E8` Values) and `34.00 B` (`7.529×` on `D=64`), while exact closed-form `R_m·μ_k` subtraction/restoration costs `0 B` KV memory and supports left-padded batched decoding via `<q, R_{t-p}μ_k> = <R_{+p}q, R_tμ_k>`.

## 3. Bare-Metal C++20 SIMD, Zero-Header CUDA `sm_89` & Pre-Bound Host Fast Path

- **Header-Only C++20 Split-Slab Scanner (`include/ez_lattice/`):**
  - Compiles bit-identically across `SCALAR`, `AVX2`, and `AVX-512+GFNI+VBMI` (`-ffp-contract=off` / `/fp:precise`), verified with `0` bit mismatches across `100,003` vectors × `9` codecs on both `DeterministicCS` and Euclidean `SphericalWilson` envelopes.
  - **Split-Slab Tile-32 SoA Layout:** Stores Stage-1 high-energy bands contiguously so Stage-1 pruning (`98.58%`–`99.93%` on OpenAI-1536d / GIST-1M) avoids touching Stage-2 DRAM slabs.
  - **SiftMax & CapCover (`include/ez_lattice/maxsim_capcover.hpp`):** Progressive multi-vector ColBERT MaxSim document pruner and guaranteed zero-false-negative (`0.0000` exact CS FNR) semantic threshold filter.
- **Zero-`#include` CUDA `sm_89` NVRTC Suite (`cuda/ez_lattice_sm89.cu`):**
  - Strictly zero `#include` directives (enforced mechanically by `scripts/verify_all.py` and `tests/test_ez_lattice.py`).
  - **Kernel A (ANNS):** Cold-L2 1M Split-Slab scanner (`3.31 Bv/s`, `3,312.4 QPS`, `0.302 ms`, `0` bit mismatches vs. CPU across `100,003` vectors × `9` codecs).
  - **v2.0 Paged `sm_89` KV Suite (`16` Zero-Spill Kernels):** `k_ez_nv_e8_roundtrip_v2`, `k_ez_build_nve8_lut_v2` (precomputes a `256 KiB` L2-hot packed-INT4 `uint32_t lut[65536]` decoded via 1-cycle PTX `bfe.s32`), `k_ez_kv_quant_append_v2` (on-chip FWHT + `R_m·μ_k` subtraction + `NV-E8`/`E8Q`/`UE5M3` encode + optional OOD guard), 12 compile-time-specialized paged GQA decode kernels (`{nve8, e8x2} × {(g1,d64), (g4,d64), (g1,d128), (g4,d128), (g7,d128), (g8,d128)}`), and `k_ez_kv_gqa_splitk_reduce_v2`. Driver-JIT telemetry confirms **`0 B` local spills** across all 16 kernels, `0/65,536` LUT mismatches, `0/100,000` roundtrip mismatches, and `<= 4.77e-7` end-to-end FP32 attention error.
  - **Zero-Copy Pre-Bound `ctypes` Host Launchers (`src/ez_lattice/nvrtc_kv_v2.py`):** Slotted `QuantAppendLauncherV2` and `GqaDecodeLauncherV2` pre-bind invariant pointer/scalar args per layer and reuse pre-allocated flat Split-K scratch buffers plus pre-transposed BF16 `P_EZ_K` matmul (`fast_bf16_q_proj=True`, with FP32 exact parity `<= 5.39e-6`), eliminating Python launch overhead and sweeping 6/6 eager BF16 live `tok/s` regimes (`1.01×`–`1.19×`) with zero CUDA source changes.

## 4. Alignment-Preserving LLM KV & Pythagorean OOD Guard

- **Top-`r` Outlier Protection:** Preserves top principal Key modes (including safety/refusal subspace directions) at high scalar precision while compressing mid-rank bands with `NV-E8`/`E8Q`.
- **Zero-Matvec Pythagorean OOD Tail Guard:** Computes exact dropped-tail energy via `‖z_tail‖₂² = ‖x‖₂² - ‖P_EZ x‖₂²` without storing or multiplying by `U_tail`. Whenever `‖z_tail‖₂² > τ_OOD`, the token triggers a bounded INT8 tail fallback, enforcing Theorem T3b (`0 / 256` ceiling violations on orthogonal spike stress tests; `118.5×`–`183.2×` lower max logit error on `Qwen2.5-7B-Instruct` and `170.6×` on `SmolLM2-1.7B`).

## 5. Pillar I Formal Proof Tower (43 Lean 4.37.0 Theorems + 16 Neg Controls + Z3/SymPy)

All positive Lean files compile with `lean -D warningAsError=true -D warn.sorry=true`, **0 Mathlib imports**, **0 `sorryAx`**, **0 `native_decide`**, and **0 `grind`**, audited via `#print axioms` inside `scripts/verify_all.py`.

| Artifact | Scope & Key Theorems | Audited Count |
| :--- | :--- | :--- |
| [`proofs/lean/EZLatticeAllocation.lean`](../proofs/lean/EZLatticeAllocation.lean) | Schur-Horn / AM-GM spectral distortion bound, metadata-exact bit-budget feasibility, finite-`D` split payback floor, isotropic collapse optimality | **7 theorems** |
| [`proofs/lean/CompositeBandBounds.lean`](../proofs/lean/CompositeBandBounds.lean) | Composite-band deterministic Cauchy-Schwarz UCB, Euclidean `l2 <= l1` tightness, Split-Slab two-stage pruning soundness, SiftMax MaxSim upper bound, CapCover zero-FNR | **12 theorems** |
| [`proofs/lean/FusedBasisSafety.lean`](../proofs/lean/FusedBasisSafety.lean) | Offline `W_V`/`W_O` orthogonal folding exactness, Pre-RoPE orthogonal centering invariance, Pythagorean zero-matvec tail energy, Theorem T3b OOD logit ceiling, Split-K online-softmax weighted merge exactness | **10 theorems** |
| [`proofs/lean/MetricValueFolding.lean`](../proofs/lean/MetricValueFolding.lean) | Tikhonov-damped GQA metric folding & zero-blowup ceiling, shift-covariant bijective `NV-E8` coset roundtrip, 2-stage residual contraction, paged scale floor & token address bijection, whole-pair RoPE norm/tail invariance & `R_m·μ_k` separation, on-chip FWHT Value invariance | **14 theorems** |
| [`proofs/lean/neg/`](../proofs/lean/neg/) | 16 adversarial negative controls (9 v1 core + 7 v2 algebraic KV controls: `neg_mismatched_gqa_fold`, `neg_negative_tikhonov_blowup`, `neg_noncovariant_voronoi_wrap`, `neg_unbilled_page_scale`, `neg_paged_offset_overflow`, `neg_split_rope_pair_drift`, `neg_missing_fwht_inverse`) | **16/16 fail `rc=1`** |
| [`proofs/symbolic/verify_ez_analytic.py`](../proofs/symbolic/verify_ez_analytic.py) | 11 Z3 `QF_NRA` UNSAT/SAT + SymPy certificates (EZ convexity, Schur-Horn AM-GM, T3b OOD ceiling, Tikhonov zero-blowup, RoPE pair norm & left-pad shift identity, `det(B_{E_8})=1`, `4^8=65,536` cosets, `G(E₈)=929/12960`, FWHT invariance, metadata-exact lower hulls) | **`all_passed: true`** |
