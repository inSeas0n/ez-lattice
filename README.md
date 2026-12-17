<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg">
    <img alt="EZ-Lattice: Anisotropic SVD and Metadata-Exact Mixed-Lattice Quantization for ANNS and LLM KV Caches" src="assets/hero-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/inSeas0n/ez-lattice/releases"><img src="https://img.shields.io/badge/Version-v2.0.0-1a73e8?style=flat-square" alt="Version v2.0.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25325788"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25325788-1a73e8?style=flat-square" alt="Zenodo DOI v2.0.0"></a>
  <a href="https://github.com/inSeas0n/ez-lattice/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/inSeas0n/ez-lattice/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT_%2F_CC0--1.0-188038?style=flat-square" alt="Licenses: MIT and CC0-1.0"></a>
  <a href="https://jordanendres.com/ez-lattice"><img src="https://img.shields.io/badge/Explorer-jordanendres.com-7472fe?style=flat-square" alt="Interactive Explorer"></a>
  <a href="https://jordanendres.com/papers/ez-lattice.pdf"><img src="https://img.shields.io/badge/Monograph-15pp_PDF-0f9d58?style=flat-square" alt="15-Page Monograph PDF"></a>
</p>

<!-- fleet:constellation:start -->
> **[@inSeas0n Research Constellation](https://github.com/inSeas0n)** · [Pillar II · Silicon & ML](https://jordanendres.com/systems) · Related: [`Cone-RaBitQ`](https://github.com/inSeas0n/Cone-RaBitQ) · [`lattice-simd`](https://github.com/inSeas0n/lattice-simd) · [`SphereLUT`](https://github.com/inSeas0n/SphereLUT) · [Agent Index](llms.txt) · [All 17 Repos](https://github.com/inSeas0n/inSeas0n/blob/main/docs/CATALOG.md)
<!-- fleet:constellation:end -->

# EZ-Lattice (`v2.0.0`)

Modern zero-codebook vector quantizers (`RaBitQ`, `TurboQuant`, `E8Q-FS`, `Cone-RaBitQ`) apply a random orthogonal rotation before quantizing every coordinate block at a uniform bitrate. That rotation equalizes variances for spherical shaping, yet destroys the steep spectral anisotropy present in real neural embeddings and LLM KV caches—sacrificing `4.8` to `33.0 dB` of SQNR.

**EZ-Lattice (`v2.0.0`)** keeps `0 B` of learned codebook RAM and **zero model weight mutation** while preserving spectral structure: it unifies Ledoit–Wolf-regularized SVD, a **metadata-exact** Extended-Zador (EZ) mixed-lattice dynamic program (`E₈`, `BW₁₆`, `NR₁₆`, `𝒢₂₄`, `Λ₂₄`), zero-padding band equalizers, exact `R_m·μ_k`-separated whole-pair RoPE Keys paired with on-chip FWHT + bijective `NV-E8` + `UE5M3` Values (`64.0 B = 8.000×`), bare-metal C++20 `AVX-512+GFNI+VBMI` & 16 zero-spill zero-`#include` CUDA `sm_89` kernels with pre-bound zero-copy host launchers, a Pythagorean OOD tail guard, and **43 pure-`Init` Lean 4.37.0 theorems (+16 failing negative controls)**.

### Key Verified Results (`v2.0.0`)

| Pillar / Suite | Baseline | **EZ-Lattice (`v2.0.0`)** | Measured Gain / Verdict |
| :--- | :--- | :--- | :--- |
| **Lean 4.37.0 + Z3/SymPy Tower** | Exact formal specs | **43 pure-`Init` theorems (`0` Mathlib) + 16 neg gates** | **`0 sorryAx` · 16/16 neg `rc=1` · `0.0047 dB` `N(0,I)` drift** |
| **Suite A: Cold-L3 CPU ANNS (`0 B` RAM)** | `Cone-RaBitQ` / `E8Q-FS` | **GIST `0.972–0.983` R@10 · `3,081.5 QPS` (8T)** | **`+11.0..+17.0 pp` (`p<1e-4`) · `2.95×` QPS · `99.93%` S1 prune** |
| **Suite A: Hippo-768d & OpenAI-1536d** | `Cone-RaBitQ` / `EZPQ` | **Hippo `+26.7 pp` · OpenAI `1,591 QPS` (`2.84×`)** | **`40×` OpenAI SW CapCover FPR cut · `0` exact FNR** |
| **Native `sm_89` Paged KV Silicon (`0` spills)** | BF16 SDPA / `E8Q×2` | **`1.46×–4.00×` Cold-L2 · `6/6` Live Eager Wins (`1.01×–1.19×`)** | **`0 B` spills · `<=4.77e-7` E2E · `509–837 tok/s` (BF16 OOMs)** |
| **Native `Qwen2.5-7B-Instruct` (`64.0 B = 8.00×`)** | Centered `TQ` / `E8-KV` | **`7.067` WT2-8K (`s4`) · `61.7%` GSM8K-128 · `86.5%` ARC-200** | **Beats both centered baselines `5/5` `s0` PPLs · `100%` 32K NIAH/VT** |
| **Native `SmolLM2-1.7B` (`34.0 B = 7.53×`, 0 bias)** | Centered `TQ` / `E8-KV` | **`10.065` WT2-8K (`s4`) · `10.960` (`s0`) · `29.0%` ARC-200** | **Beats both centered baselines `5/5` `s0` PPLs (`-3.7..-5.8` @8K) · `0/256` T3b** |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
    <img alt="EZ-Lattice Suite A ANNS and Suite B Cross-Architecture LLM KV Benchmarks" src="assets/benchmarks-light.svg" width="100%">
  </picture>
</p>

## 60-Second Quickstart & Verification

```bash
# 1. Master read-only audit (43 Lean 4.37.0 + 16 neg + Z3/SymPy + holdouts + results + SHA256)
CUDA_VISIBLE_DEVICES=-1 uv run --no-sync python scripts/verify_all.py --check-clean-git

# 2. C++20 3-ISA 100,003-vector × 9-codec bit-exact parity (Scalar, AVX2, AVX-512+GFNI+VBMI)
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release -DEZ_LATTICE_BUILD_TESTS=ON -DEZ_LATTICE_BUILD_PYTHON=OFF
cmake --build build/cpp -j && ctest --test-dir build/cpp --output-on-failure

# 3. Python tests, lint, cross-platform typecheck & offline 15-page monograph
uv run ruff check . && uv run ty check --python-platform linux . && uv run pytest -q
tectonic -X compile --only-cached paper/ez_lattice_frontier.tex
```

## Deep-Dive Documentation

- **Architecture, Kernels & Formal Proofs:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Offline Ledoit–Wolf + metadata-exact EZ DP, v2.0 Honest-Kill Value ablation (on-chip FWHT + bijective `NV-E8` + `UE5M3`), whole-pair RoPE + `R_m·μ_k` separation, Split-Slab C++20 & 16 zero-spill `sm_89` kernels + pre-bound host launchers, Pythagorean OOD guard, all 43 Lean 4.37.0 theorems, and 16/16 failing negative controls.
- **Full Benchmarks & Honest Boundaries:** [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Phase 0 falsification, Suite A CPU (GIST-1M, Hippo-768d, OpenAI-1536d, Text2Image-200K near-isotropic boundary, ColBERT-96d SiftMax), Phase 2A & v2.0 native `sm_89` Cold-L2 + 6/6 live `tok/s` sweep, deepened Suite B (`Qwen2.5-7B-Instruct` & `SmolLM2-1.7B`), and apples-to-apples mean-centered (`R_m·μ_k`) baseline ablations.
- **Technical Monograph & Machine Index:** [`paper/ez_lattice_frontier.tex`](paper/ez_lattice_frontier.tex) · [15-Page Monograph PDF](https://jordanendres.com/papers/ez-lattice.pdf) · [Interactive Explorer](https://jordanendres.com/ez-lattice) · [`llms.txt`](llms.txt) · [`AGENTS.md`](AGENTS.md) · [`SHA256SUMS.txt`](SHA256SUMS.txt) · DOI [`10.5281/zenodo.25325788`](https://doi.org/10.5281/zenodo.25325788) (Concept: `10.5281/zenodo.25270857` · v1.0.0: `10.5281/zenodo.25270858`).

<details>
<summary>BibTeX Citation (EZ-Lattice v2.0.0)</summary>

```bibtex
@software{endres2026ezlattice,
  author       = {Jordan D. Endres},
  title        = {EZ-Lattice: Anisotropic Spectral Decomposition, Metadata-Exact Mixed-Lattice Bin-Packing, and Covering-Bound Progressive Retrieval for Vector Search and LLM KV Caches},
  year         = {2026},
  month        = dec,
  version      = {2.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25325788},
  url          = {https://doi.org/10.5281/zenodo.25325788}
}
```

</details>

## Licensing & Attribution

- **Code** (`src/`, `include/`, `cuda/`, `python/`, `scripts/`, `bench/`, `tests/`): **MIT** ([LICENSE](LICENSE)). **Proofs & Data** (`proofs/`, `results/`): **CC0-1.0** ([LICENSE-DATA-CC0](LICENSE-DATA-CC0)). **Monograph** (`paper/`): **CC-BY-4.0** ([LICENSE-DOCS-CC-BY-4.0](LICENSE-DOCS-CC-BY-4.0)).
- **Author:** Jordan D. Endres — Independent Researcher ([jordanendres.com](https://jordanendres.com) · [ORCID `0009-0007-1081-324X`](https://orcid.org/0009-0007-1081-324X) · [jdendres93@gmail.com](mailto:jdendres93@gmail.com)).

*AI Assistance Disclosure:* Research tooling, formalization scripts, kernel implementations, and manuscript drafts are developed with AI assistance (**Gemini 4 Neon xHigh**); all mathematical statements, Lean 4.37.0 / Z3 proofs, cross-ISA parity suites, and empirical benchmarks are independently machine-verified and human-reviewed.

*Affiliation Disclaimer:* This work is independent research by Jordan D. Endres and is not affiliated with, endorsed by, sponsored by, or officially connected to Google LLC, Google DeepMind, or Alphabet Inc. Any references to Gemini or Google products denote third-party tools used or evaluated; all trademarks belong to their respective owners.
