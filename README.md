# EZ-Lattice

**Anisotropic SVD + Bin-Packed Mixed-Lattice Quantization & Covering-Bound Progressive Retrieval (`ANNS / MaxSim + Long-Context LLM KV Cache`)**

Author: **Jordan D. Endres** (`Independent Researcher`, ORCID [0009-0007-1081-324X](https://orcid.org/0009-0007-1081-324X), [jordanendres.com](https://jordanendres.com)).

> **Affiliation Disclaimer:** This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.

---

## Highlights & Verified Milestones

1. **Pillar I — Pure `Init`-Only Lean 4.37.0 Proof Tower + Z3/SymPy Certificates (`0` Mathlib, `0 sorryAx`, `0 native_decide`, `0 grind`):**
   - **26 formally audited theorems** across [`EZLatticeAllocation.lean`](proofs/lean/EZLatticeAllocation.lean) (7), [`CompositeBandBounds.lean`](proofs/lean/CompositeBandBounds.lean) (11), and [`FusedBasisSafety.lean`](proofs/lean/FusedBasisSafety.lean) (8).
   - **6 mandatory failing negative controls** in [`proofs/lean/neg/`](proofs/lean/neg/) verified to exit `rc = 1`.
   - **Z3 `QF_NRA` + SymPy certificates** in [`proofs/symbolic/verify_ez_analytic.py`](proofs/symbolic/verify_ez_analytic.py) (`results/symbolic_certificates.json`).
2. **Phase 0 — Metadata-Exact Sealed-Holdout Spectral Falsification (`0 B` GPU):**
   - Blind isotropic $\mathcal{N}(0, I)$ negative controls (`768d` & `128d`, `1.0b` & `2.0b`): Ledoit–Wolf $\hat{\alpha}_{\mathrm{LW}} = 1.0000$, max drift **`+0.00465 dB`** ($\le 0.05\text{ dB}$ gate).
   - Blind-holdout `1.0 bpd` / `2.0 bpd` SQNR gains at **exact matched end-to-end bytes/vector**:
     - **GIST-1M (`960d`):** `+13.65 dB` (`-95.7%` MSE; `+43.64 dB` IP-SQNR) / `+13.27 dB`; IVF-1024 residual `+6.12 dB` / `+5.42 dB`.
     - **Hippo RAG (`768d`):** `+9.30 dB` (`-88.3%` MSE) / `+11.44 dB`; IVF-64 residual `+4.65 dB` / `+6.51 dB`.
     - **OpenAI (`1536d`):** `+4.84 dB` (`-67.2%` MSE; `+12.01 dB` IP-SQNR) / `+4.09 dB`; IVF-256 residual `+3.90 dB` / `+3.23 dB`.
     - **ColBERT (`96d` real tokens):** `+6.63 dB` (`-78.3%` MSE) / `+4.60 dB`.
     - **Qwen2.5-1.5B live CPU KV (WikiText-2 holdout, `pos >= 4`):** Post-RoPE Keys **`+4.21` to `+32.97 dB`** (`+7.41` to `+44.87 dB` QW IP-SQNR); Value cache **`+0.01` to `+1.60 dB`** (zero `1.0 bpd` regressions via Shannon/Zador CV payback gate).
3. **Pillar II — Bare-Metal C++20 `AVX-512+GFNI+VBMI` & Zero-Header CUDA `sm_89`:**
   - **Cross-ISA Bit-Exact Parity (`0` mismatches):** `100,003` vectors × `9` codecs bit-exact across `cpp_scalar`, `cpp_avx2`, `cpp_avx512` (`ctest`), and dynamic NVRTC `cuda/ez_lattice_sm89.cu` (`0` `#include` directives, `179.7 ms` compile, `73,633 B` PTX, `max_abs_diff = 0.0`).
   - **Suite A Bare-Metal CPU (Cold-L3, `n_boot = 5,000`, `0 B` codebook RAM):**
     - **GIST-1M:** `0.972–0.983` direct Recall@10 (**`+11.0` to `+17.0 pp`** vs. isotropic, $p < 10^{-4}$), **`2,980.5 QPS` (8T)** (`18.7×` isotropic), **`99.83%`** Stage-1 pruning, **`2.14%` CapCover FPR at `0.0000` FNR**.
     - **Hippo-768d:** `0.434–0.491` direct Recall@10 (**`+11.1` to `+27.2 pp`**, $p < 10^{-4}$); beats `Cone-RaBitQ`, `E8Q-FS`, `RaBitQ`, `TurboQuant`, and `EZPQ`.
     - **OpenAI-1536d:** `0.761–0.828` direct Recall@10 (**`+2.2` to `+7.5 pp`**, $p \le 0.006$), `1.43×–1.71×` higher 8T QPS than isotropic.
     - **Text2Image-200K (honest near-isotropic boundary):** Centered biorthogonal `0.369` vs. `0.361` isotropic (`+0.8 pp`, $p = 0.588$); uncentered biorthogonal degrades `-9.6 pp` due to rank-1 cross-modal mean amplification (`+10.4 pp` centering ablation).
     - **ColBERT-96d SiftMax:** `1.000` Recall@10 (`exact` & `SW`), `34.7 QPS` across `14,400` real tokens.
   - **Phase 2A GPU (`sm_89`, RTX 4070 Ti SUPER, peak `1.49 GiB` VRAM):**
     - Cold-L2 1M GPU ANNS: **`3.418 Bv/s` (`3,417.6 QPS`, `0.293 ms`)** on EZ Primary Slab vs. `1.070 Bv/s` (`1,069.6 QPS`) isotropic (**`3.20×` speedup**).
     - Kernel B Fused KV Decode: `1.63e-08` parity at $S=2048$, **`11.91×` KV compression** (`43 B` vs. `512 B/tok/head`), `142.95 µs/head` ($S=2\text{K}$) to `1,932.4 µs/head` ($S=32\text{K}$).
4. **Suite B — `Qwen/Qwen2.5-7B-Instruct` Long-Context KV-Cache Evaluation (Peak `9.57 GiB << 12 GiB` VRAM, `0` Decontamination Overlaps):**
   - **Perplexity & Long-Context Retrieval (100% metadata + amortized OOD fallback bytes billed):**
     - **`EZ_Lattice_k2v2` (`67.48 B/tok/head`, `2.109 bpd` eff. — strictly `< 68.00 B` `TurboQuant`/`E8_KV`):** WT2 `512/2K/4K/8K` = **`7.875 / 5.780 / 6.248 / 7.122`** (`Val 2K = 5.250`), crushing `TurboQuant_k2v2` (`8.657 / 6.456 / 6.743 / 7.621`), `E8_KV_k2v2` (`8.660 / 6.501 / 6.770 / 7.680`), and `KIVI_k2v2` (`80 B`: `9.154 / 6.941 / 7.352 / 8.565`), with **`100.0%` (`12/12`) `4K–32K` NIAH** (vs. `50.0%` `KIVI`) and **`90.6%` (`29/32`) ARC-Challenge** (`+9.4 pp` over `TurboQuant`/`E8_KV`, vs. `87.5%` FP16).
     - **`EZ_Lattice_1p5b` (`52.62 B/tok/head`, `1.645 bpd` eff.):** Beats `80 B` `KIVI_k2v2` across all four WikiText-2 lengths (`8.623 / 6.865 / 7.304 / 8.267`) using `34.2%` less memory.
     - **`EZ_Lattice_k3v2` (`81.91 B/tok/head`, `2.560 bpd` eff. — `< 84.00 B` `TurboQuant_k3v2`):** WT2 **`7.439 / 5.630 / 6.011 / 6.848`** (`Val 2K = 5.132`), **`100.0%` (`12/12`) `4K–32K` NIAH**.
   - **Alignment / Safety-Subspace & OOD Tail-Energy Ablation (`n_boot = 5,000`):**
     - Guarded `EZ_Lattice_k2v2` cuts OOD logit KL by **`-59.4%`** vs. unguarded (`0.4092` vs. `1.0072`; combined KL reduction $p = 0.0004$), beats `TurboQuant` (`0.5300`) and `E8_KV` (`0.5969`), achieves highest safety hidden-state cosine (`0.9752`, $p < 10^{-4}$ vs. unguarded `0.9603`), and passes the orthogonal-tail spike stress test with **`0 / 256` Theorem T3b ceiling violations** (`1.19` vs. `217.44` unguarded max logit error — **`183.2×` reduction**).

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
