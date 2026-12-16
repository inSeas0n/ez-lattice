# EZ-Lattice

**Anisotropic SVD + Bin-Packed Mixed-Lattice Quantization & Covering-Bound Progressive Retrieval (`ANNS / MaxSim + Long-Context LLM KV Cache`)**

Author: **Jordan D. Endres** (`Independent Researcher`, ORCID [0009-0007-1081-324X](https://orcid.org/0009-0007-1081-324X), [jordanendres.com](https://jordanendres.com)).

> **Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.

---

## Highlights & Verified Milestones (`v1.0.0`)

1. **Pillar I — Pure `Init`-Only Lean 4.37.0 Proof Tower + Z3/SymPy Certificates (`0` Mathlib, `0 sorryAx`, `0 native_decide`, `0 grind`):**
   - **29 formally audited theorems** across [`EZLatticeAllocation.lean`](proofs/lean/EZLatticeAllocation.lean) (7), [`CompositeBandBounds.lean`](proofs/lean/CompositeBandBounds.lean) (12, incl. Euclidean $\ell_2 \le \ell_1$ composite-band tightness), and [`FusedBasisSafety.lean`](proofs/lean/FusedBasisSafety.lean) (10, incl. Pre-RoPE orthogonal centering invariance and Split-K online-softmax weighted merge exactness).
   - **9 mandatory failing negative controls** in [`proofs/lean/neg/`](proofs/lean/neg/) verified to exit `rc = 1`.
   - **Z3 `QF_NRA` + SymPy certificates** in [`proofs/symbolic/verify_ez_analytic.py`](proofs/symbolic/verify_ez_analytic.py) (`results/symbolic_certificates.json`).
2. **Phase 0 — Metadata-Exact Sealed-Holdout Spectral Falsification (`0 B` GPU):**
   - Blind isotropic $\mathcal{N}(0, I)$ negative controls (`768d` & `128d`, `1.0b` & `2.0b`): Ledoit–Wolf $\hat{\alpha}_{\mathrm{LW}} = 1.0000$, max drift **`+0.00465 dB`** ($\le 0.05\text{ dB}$ gate).
   - Blind-holdout `1.0 bpd` / `2.0 bpd` SQNR gains at **exact matched end-to-end bytes/vector**:
     - **GIST-1M (`960d`):** `+13.65 dB` (`-95.7%` MSE; `+43.64 dB` IP-SQNR) / `+13.27 dB`; IVF-1024 residual `+6.12 dB` / `+5.42 dB`.
     - **Hippo RAG (`768d`):** `+9.30 dB` (`-88.3%` MSE) / `+11.44 dB`; IVF-64 residual `+4.65 dB` / `+6.51 dB`.
     - **OpenAI (`1536d`):** `+4.84 dB` (`-67.2%` MSE; `+12.01 dB` IP-SQNR) / `+4.09 dB`; IVF-256 residual `+3.90 dB` / `+3.23 dB`.
     - **ColBERT (`96d` real tokens):** `+6.63 dB` (`-78.3%` MSE) / `+4.60 dB`.
     - **Qwen2.5-1.5B live CPU KV (WikiText-2 holdout, `pos >= 4`):** Post-RoPE Keys **`+4.21` to `+32.97 dB`** (`+7.41` to `+44.87 dB` QW IP-SQNR); Value cache **`+0.01` to `+1.60 dB`** (zero `1.0 bpd` regressions via Shannon/Zador CV payback gate).
3. **Pillar II — Bare-Metal C++20 `AVX-512+GFNI+VBMI` (Dual-Mode CS + Spherical-Wilson) & Zero-Header CUDA `sm_89`:**
   - **Cross-ISA Bit-Exact Parity (`0` mismatches):** `100,003` vectors × `9` codecs bit-exact across `cpp_scalar`, `cpp_avx2`, `cpp_avx512` (`ctest`, both `DeterministicCS` and `SphericalWilson` envelopes, `0` cases with $\mathrm{SW} > \mathrm{CS}$), and dynamic NVRTC `cuda/ez_lattice_sm89.cu` (`0` `#include` directives, `max_abs_diff = 0.0`).
   - **Suite A Bare-Metal CPU (Cold-L3, `n_boot = 5,000`, `0 B` codebook RAM):**
     - **GIST-1M:** `0.972–0.983` direct Recall@10 (**`+11.0` to `+17.0 pp`** vs. isotropic, $p < 10^{-4}$), **`3,081.5 QPS` (8T)** (`2.95×` isotropic SW / `18×` CS), **`99.93%`** Stage-1 pruning (`97.1%–99.2%` even under exact CS), **`0.25%` SW CapCover FPR at `0.0000` FNR** (`2.14%` exact CS).
     - **Hippo-768d:** `0.446–0.499` direct Recall@10 (**`+10.8` to `+26.7 pp`**, $p < 10^{-4}$), `0.11%–0.16%` SW CapCover FNR cutting FPR by `53%`; beats `Cone-RaBitQ`, `E8Q-FS`, `RaBitQ`, `TurboQuant`, and `EZPQ`.
     - **OpenAI-1536d:** `0.761–0.828` direct Recall@10 (**`+2.2` to `+7.5 pp`**, $p \le 0.006$), **`1,370–1,591 QPS` (8T)** (`2.0×–2.84×` isotropic), **`98.58%–99.37%`** Stage-1 pruning, **`40×` CapCover FPR reduction** (`2.48%–2.81%` at `0.08%–0.56%` FNR).
     - **Text2Image-200K (honest near-isotropic boundary):** Centered biorthogonal `0.369` vs. `0.361` isotropic (`+0.8 pp`, $p = 0.588$); `1,278–1,344 QPS` (`1.2×–1.25×` isotropic); `8.5×` SW CapCover FPR cut (`0.118`).
     - **ColBERT-96d SiftMax:** `1.000` Recall@10 (`exact` & `SW`), `33.0 QPS` across `14,400` real tokens.
   - **Phase 2A GPU (`sm_89`, RTX 4070 Ti SUPER, peak `<= 10.07 GiB` VRAM):**
     - Cold-L2 1M GPU ANNS: **`3.31 Bv/s` (`3,312.4 QPS`, `0.302 ms`)** on EZ Primary Slab vs. `1.05 Bv/s` (`1,046.7 QPS`) isotropic (**`3.16×` speedup**).
     - **Compile-Time-Specialized GQA-Fused Zero-LUT Split-K KV Decode (`NvrtcTorchBridge`):** Exact FP32 parity **`6.52e-09`** (`Qwen2.5-7B` `28Q/4KV`, `D=128`) and **`7.68e-09`** (`SmolLM2-1.7B` `32Q/32KV`, `D=64`); beats native PyTorch BF16 `SDPA` across cold-L2 `28Q/4KV` up to **`1.64×`** (`170.0 µs` vs. `278.2 µs` at `B=32, S=2K`; `204.6 µs` vs. `310.3 µs` `1.52×` at `B=8, S=8K`; `128.0 µs` vs. `187.3 µs` `1.46×` at `B=1, S=32K`) at **`11.91×` KV compression**.
     - **Live End-to-End GPU-Resident Autoregressive Decode `tok/s`:** Accelerates `Qwen/Qwen2.5-3B` up to **`1.40×`** (`B=1, S=8K`: `42.1` vs. `30.1 tok/s`; `B=4, S=8K`: `192.1` vs. `152.7 tok/s`, `1.26×`; `B=8, S=8K`: `363.5` vs. `337.4 tok/s`, `1.08×`, `-2.15 GiB` VRAM) and `HuggingFaceTB/SmolLM2-1.7B` by **`1.15×`** at `B=8, S=4K` (`413.4` vs. `360.5 tok/s`, `-5.22 GiB` VRAM), while sustaining **`524.4 tok/s`** (`Qwen2.5-3B B=16, S=16K`, `7.70 GiB`) and **`853.3 tok/s`** (`SmolLM2-1.7B B=16, S=4K`, `6.01 GiB`) where BF16 OOMs `12 GiB`.
4. **Suite B — Cross-Architecture Long-Context LLM KV Evaluation (`0` Decontamination Overlaps, `<< 12 GiB` Peak VRAM):**
   - **`Qwen/Qwen2.5-7B-Instruct` (`7:1` GQA, `D=128`, peak `8.97 GiB` VRAM):**
     - **`EZ_Lattice_k2v2` (`67.48 B/tok/head`, `2.109 bpd` eff. — strictly `< 68.00 B` `TurboQuant`/`E8_KV`):** WT2 `512/2K/4K/8K` = **`7.875 / 5.780 / 6.248 / 7.122`** (`Val 2K = 5.250`), beating `TurboQuant_k2v2` (`8.657 / 6.456 / 6.743 / 7.621`), `E8_KV_k2v2` (`8.660 / 6.501 / 6.770 / 7.680`), and `KIVI_k2v2` (`80 B`: `9.154 / 6.941 / 7.352 / 8.565`), with **`100.0%` (`12/12`) `4K–32K` NIAH**, **`89.0%` (`89/100`) ARC-Challenge** (`+3.0 pp` over `TurboQuant`/`KIVI`, `+4.0 pp` over `E8_KV`, vs. `93.0%` FP16), and **`78.1%` (`25/32`) zero-shot `512`-tok GSM8K** (**`+12.5 pp`** over `TurboQuant` `65.6%`, **`+18.8 pp`** over `E8_KV` `59.4%`, **`+21.9 pp`** over `KIVI` `56.2%`, matching/exceeding `FP16` `75.0%` at `7.59×` KV compression).
     - **`EZ_Lattice_1p5b` (`52.62 B/tok/head`, `1.645 bpd` eff.):** Beats `80 B` `KIVI_k2v2` across all four WikiText-2 lengths (`8.623 / 6.864 / 7.304 / 8.267`) using `34.2%` less memory.
     - **`EZ_Lattice_k3v2` (`81.91 B/tok/head`, `2.560 bpd` eff. — `< 84.00 B` `TurboQuant_k3v2`):** WT2 **`7.439 / 5.630 / 6.011 / 6.848`** (`Val 2K = 5.132`), **`100.0%` (`12/12`) `4K–32K` NIAH**.
     - **Alignment / OOD Ablation (`n_boot = 5,000`):** Guarded `EZ_Lattice_k2v2` cuts OOD logit KL by **`-59.4%`** vs. unguarded (`0.4092` vs. `1.0072`; combined KL reduction $p = 0.0004$), beats `TurboQuant` (`0.5300`) and `E8_KV` (`0.5969`), achieves highest safety hidden-state cosine (`0.9752`, $p < 10^{-4}$ vs. unguarded `0.9603`), and incurs **`0 / 256` Theorem T3b violations** (`1.19` vs. `217.44` unguarded max logit error — **`183.2×` reduction**).
   - **`HuggingFaceTB/SmolLM2-1.7B` (`llama`, zero `k_proj` bias, `32:32` MHA, `D=64`, peak `6.57 GiB` VRAM):**
     - **`EZ_Lattice_k2v2` (`34.72 B/tok/head < 36.00 B`):** Beats `E8_KV_k2v2`, `TurboQuant_k2v2`, `KIVI_k2v2`, `SQuat_k2v2`, and `RaBitQ_KV` across all 5 PPL metrics (`WT2 512..8K = 10.440 / 8.617 / 9.684 / 11.188`, `Val 2K = 7.214`), achieves highest refusal-direction cosine (`0.9855` vs. `0.9648` `E8_KV` / `0.9613` `TurboQuant`, $p < 10^{-4}$ vs. unguarded), lowest safety KL (`0.0367`), and **`0 / 256` Theorem T3b violations** (`0.82` vs. `142.81` unguarded).
     - **`EZ_Lattice_k3v2` (`43.11 B/tok/head < 44.00 B`):** Beats `TurboQuant_k3v2` across all four WT2 lengths (`9.068 / 7.153 / 8.463 / 9.719`) and achieves **`100.0%` (`12/12`) `1K–7.7K` NIAH**.

---

## Quick Verification

```powershell
# 1. Read-only master formal + empirical + checksum verifier (leaves git status clean)
uv run python scripts/verify_all.py --check-clean-git

# 2. Python tests, lint, and cross-platform typecheck
uv run pytest -v
uv run ruff check
uv run ty check --python-platform win32
uv run ty check --python-platform linux

# 3. C++20 3-ISA 100K-vector 9-codec bit-exact parity
ctest --test-dir build/cpp --output-on-failure
```

---

## Licensing & AI Assistance Disclosure

- Source code (`src/`, `include/`, `cuda/`, `python/`, `scripts/`, `bench/`, `tests/`): **MIT License** ([`LICENSE`](LICENSE)).
- Formal proof certificates (`proofs/`) and empirical results (`results/`): **CC0 1.0 Universal** ([`LICENSE-DATA-CC0`](LICENSE-DATA-CC0)).
- Technical monograph (`paper/`): **CC-BY-4.0** ([`LICENSE-DOCS-CC-BY-4.0`](LICENSE-DOCS-CC-BY-4.0)).

*AI Assistance Note:* Built with AI research, formalization, and kernel-engineering assistance from **Gemini 4 Neon xHigh**; every theorem, cross-ISA kernel, numerical certificate, and empirical benchmark is mechanically verified by Lean 4.37.0, Z3/SymPy, `ctest`, `pytest`, and `scripts/verify_all.py`.
